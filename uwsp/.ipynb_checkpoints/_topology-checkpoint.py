"""Vertex-graph tables for flow routing on an underworld3 mesh.

Quagmire built its flow network on a ``stripy`` Delaunay triangulation of the
mesh points. Underworld3 already holds the full mesh topology in its DMPlex, so
the same tables are read straight from the plex here:

* the cell-vertex table (the triangles Quagmire called ``simplices``),
* the edge graph (Quagmire's ``natural_neighbours``),
* the lumped nodal area :math:`A_i = \\sum_{c \\ni i} |c| / n_c`
  (Quagmire's ``ntriw``, generalised to any cell type),
* the vertices on the outer boundary (Quagmire's ``bmask``).

The bulk plex queries use the underworld3 helpers
:func:`underworld3.utilities._plex_topology.closure_points` and
:func:`underworld3.utilities._plex_topology.section_offsets`, so nothing here
loops over points in Python except the per-cell volume call.

All functions are rank-local. Indices returned are offsets into the *local*
vector of the DM whose section is passed in.
"""

import numpy as np
from petsc4py import PETSc

from underworld3.utilities._plex_topology import closure_points, section_offsets
from underworld3.utilities.dm_labels import label_stratum_indices


def vertex_offsets(dm, section):
    """Local vector offset of every vertex of ``dm`` in ``section``.

    Parameters
    ----------
    dm : PETSc.DMPlex
    section : PETSc.Section
        A section with exactly one dof per vertex (a P1 scalar field).

    Returns
    -------
    v_start : int
        First vertex point of the plex chart.
    offsets : numpy.ndarray
        ``offsets[p - v_start]`` is the local dof of vertex point ``p``.
    """
    v_start, v_end = dm.getDepthStratum(0)
    return v_start, section_offsets(section, np.arange(v_start, v_end))


def cell_vertex_table(dm, section):
    """Vertices of every local cell, as local dof indices.

    For a triangle mesh this is the ``(n_cells, 3)`` simplex table that
    Quagmire took from stripy; quadrilateral meshes give ``(n_cells, 4)``.
    """
    v_start, offsets = vertex_offsets(dm, section)
    c_start, c_end = dm.getHeightStratum(0)
    cells = closure_points(dm, np.arange(c_start, c_end), 0)
    return offsets[cells - v_start]


def edge_table(dm, section):
    """The two end vertices of every local edge, as local dof indices.

    The edges of the plex *are* the natural-neighbour graph: two vertices are
    neighbours exactly when an edge joins them, for any cell type.
    """
    v_start, offsets = vertex_offsets(dm, section)
    e_start, e_end = dm.getDepthStratum(1)
    edges = closure_points(dm, np.arange(e_start, e_end), 0)
    return offsets[edges - v_start]


def natural_neighbour_table(edges, npoints):
    """Pack the edge graph into Quagmire's natural-neighbour layout.

    Returns
    -------
    neighbours : numpy.ndarray of int, shape (npoints, max_count + 1)
        Row ``i`` is ``[i, n_1, n_2, ..., -1, -1]``: the node itself first,
        then its edge neighbours, padded with ``-1``.
    count : numpy.ndarray of int, shape (npoints,)
        Number of valid entries in each row, the node itself included.
    """
    pairs = np.vstack((edges, edges[:, ::-1]))
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]

    degree = np.bincount(pairs[:, 0], minlength=npoints)
    first = np.zeros(npoints, dtype=np.int64)
    first[1:] = np.cumsum(degree)[:-1]
    column = np.arange(pairs.shape[0]) - first[pairs[:, 0]] + 1

    neighbours = np.full((npoints, degree.max() + 1), -1, dtype=PETSc.IntType)
    neighbours[:, 0] = np.arange(npoints)
    neighbours[pairs[:, 0], column] = pairs[:, 1]

    return neighbours, degree + 1


def nodal_area(dm, cells, npoints):
    r"""Lumped (row-sum P1 mass) area of every local vertex.

    .. math::

        A_i = \sum_{c \ni i} \frac{|c|}{n_c}

    with :math:`|c|` the cell area from ``DMPlexComputeCellGeometryFVM`` and
    :math:`n_c` its vertex count. For triangles this is Quagmire's ``ntriw``.
    Rows of vertices whose cells are not all on this rank are partial; the
    caller completes them with a ghost update.
    """
    c_start, c_end = dm.getHeightStratum(0)
    cell_area = np.array([dm.computeCellGeometryFVM(c)[0] for c in range(c_start, c_end)])

    area = np.zeros(npoints)
    share = cell_area / cells.shape[1]
    for k in range(cells.shape[1]):
        np.add.at(area, cells[:, k], share)
    return area


def ntriw(x, y, simplices):
    r"""Pointwise area and triangle count of a triangulation.

    Vectorised drop-in for ``quagmire._fortran.ntriw``. Each triangle gives a
    third of its area to each of its vertices.

    Parameters
    ----------
    x, y : numpy.ndarray, shape (n,)
        Vertex coordinates.
    simplices : numpy.ndarray of int, shape (n_tri, 3)
        Zero-based vertex indices.

    Returns
    -------
    area : numpy.ndarray, shape (n,)
    weight : numpy.ndarray of int, shape (n,)
        Number of triangles touching each vertex.
    """
    simplices = np.asarray(simplices, dtype=np.int64)
    v1x = x[simplices[:, 1]] - x[simplices[:, 0]]
    v1y = y[simplices[:, 1]] - y[simplices[:, 0]]
    v2x = x[simplices[:, 0]] - x[simplices[:, 2]]
    v2y = y[simplices[:, 0]] - y[simplices[:, 2]]
    doubled_area = np.abs(v1x * v2y - v1y * v2x)

    area = np.zeros(x.shape[0])
    weight = np.zeros(x.shape[0], dtype=np.int32)
    for k in range(3):
        np.add.at(area, simplices[:, k], doubled_area / 6.0)
        np.add.at(weight, simplices[:, k], 1)
    return area, weight


def boundary_vertices(dm, section, label_values):
    """Local dofs of vertices that close the labelled boundary faces.

    Parameters
    ----------
    label_values : list of (str, int)
        ``(label_name, value)`` pairs; each names a stratum of boundary faces
        (for example ``("All_Boundaries", 1001)``, which every underworld3 mesh
        carries, or ``("Upper", 2)``).
    """
    v_start, offsets = vertex_offsets(dm, section)
    v_end = v_start + offsets.shape[0]

    faces = [label_stratum_indices(dm.getLabel(name), value) for name, value in label_values]
    faces = np.unique(np.concatenate(faces)) if faces else np.empty(0, dtype=np.int64)
    if faces.size == 0:
        return np.empty(0, dtype=np.int64)

    # A label stratum can hold vertices directly (point boundaries such as
    # "Centre") as well as faces; keep vertices as they are.
    is_vertex = (faces >= v_start) & (faces < v_end)
    vertices = faces[is_vertex]
    faces = faces[~is_vertex]
    if faces.size:
        closure = closure_points(dm, faces, 0).ravel()
        vertices = np.concatenate((vertices, closure[closure >= 0]))

    return np.unique(offsets[vertices - v_start])
