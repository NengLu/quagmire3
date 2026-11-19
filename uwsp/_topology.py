"""Vertex-graph tables for flow routing on an underworld3 mesh.

Quagmire built its flow network on a ``stripy`` Delaunay triangulation of the
mesh points. Underworld3 already holds the full mesh topology in its DMPlex, so
the same tables are read straight from the plex here:

* the cell-vertex table (the triangles Quagmire called ``simplices``),
* the edge graph (Quagmire's ``natural_neighbours``),
* the lumped nodal area :math:`A_i = \\sum_{c \\ni i} |c| / n_c`
  (Quagmire's ``ntriw``, generalised to any cell type),
* the vertices on the outer boundary (Quagmire's ``bmask``).

The bulk plex queries use the compiled underworld3 helpers in
``underworld3.utilities._plex_topology`` (``closure_points``,
``section_offsets``, ``fill_section``) when the installed underworld3 has them
(development branch from October 2026). Older builds lack that module, and the
pure-petsc4py versions below give the same tables, only more slowly.

All functions are rank-local. Indices returned are offsets into the *local*
vector of the DM whose section is passed in.
"""

import numpy as np
from petsc4py import PETSc

from underworld3.utilities.dm_labels import label_stratum_indices


def _closure_points(dm, points, depth):
    """Points of depth ``depth`` in the closure of each of ``points``; rows padded with -1."""
    d_start, d_end = dm.getDepthStratum(depth)
    rows = []
    for p in points:
        closure = dm.getTransitiveClosure(int(p))[0]
        rows.append(closure[(closure >= d_start) & (closure < d_end)])
    width = max((len(r) for r in rows), default=0)
    table = np.full((len(rows), width), -1, dtype=np.int64)
    for i, r in enumerate(rows):
        table[i, : len(r)] = r
    return table


def _section_offsets(section, points):
    """Offset of each of ``points`` in ``section``."""
    return np.array([section.getOffset(int(p)) for p in points], dtype=np.int64)


def _fill_section(section, dm, points, ndof):
    """Set ``section`` to the chart of ``dm`` with ``ndof`` dofs on each of ``points``."""
    section.setChart(*dm.getChart())
    for p in points:
        section.setDof(int(p), ndof)
    section.setUp()


try:
    from underworld3.utilities._plex_topology import closure_points, section_offsets, fill_section
except ImportError:
    # Underworld3 builds before October 2026 have no _plex_topology module;
    # the Python versions above return identical tables.
    closure_points, section_offsets, fill_section = _closure_points, _section_offsets, _fill_section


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


def _triangles(cells):
    """Split cells into triangles: triangles as they are, quadrilaterals (cyclic vertex order) into two."""
    if cells.shape[1] == 3:
        return cells, np.arange(cells.shape[0])
    if cells.shape[1] == 4:
        tris = np.vstack((cells[:, [0, 1, 2]], cells[:, [0, 2, 3]]))
        return tris, np.concatenate((np.arange(cells.shape[0]),) * 2)
    raise ValueError(f"cells with {cells.shape[1]} vertices are not supported")


def triangle_geometry(coords, cells):
    r"""Areas and P1 basis-function gradients of the triangles of a surface mesh.

    Works for flat meshes (``cdim=2``) and for surfaces in 3-D (``cdim=3``),
    where the gradients are tangent to each triangle. Quadrilaterals are split
    into two triangles.

    Returns
    -------
    tris : numpy.ndarray of int, shape (n_tri, 3)
        Vertex indices of the triangles.
    area : numpy.ndarray, shape (n_tri,)
    grad : numpy.ndarray, shape (n_tri, 3, cdim)
        :math:`\nabla\lambda_k` of the three barycentric basis functions.
    """
    tris, _ = _triangles(np.asarray(cells))
    cdim = coords.shape[1]
    p = coords[tris]
    if cdim == 2:
        p = np.concatenate((p, np.zeros(p.shape[:2] + (1,))), axis=2)
    normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    norm = np.linalg.norm(normal, axis=1)
    area = 0.5 * norm
    unit = normal / np.maximum(norm, 1.0e-300)[:, None]
    grad = np.empty((tris.shape[0], 3, 3))
    for k in range(3):
        edge = p[:, (k + 2) % 3] - p[:, (k + 1) % 3]
        grad[:, k] = np.cross(unit, edge) / np.maximum(2.0 * area, 1.0e-300)[:, None]
    return tris, area, grad[:, :, :cdim]


def nodal_area(dm, cells, npoints, coords=None):
    r"""Lumped (row-sum P1 mass) area of every local vertex.

    .. math::

        A_i = \sum_{c \ni i} \frac{|c|}{n_c}

    with :math:`|c|` the cell area and :math:`n_c` its vertex count. For
    triangles this is Quagmire's ``ntriw``. Rows of vertices whose cells are
    not all on this rank are partial; the caller completes them with a ghost
    update. With ``coords`` (node coordinates in the same numbering as
    ``cells``) triangle and quadrilateral areas are computed in one vectorised
    pass; otherwise ``DMPlexComputeCellGeometryFVM`` is called cell by cell.
    """
    if coords is not None and cells.shape[1] in (3, 4):
        _, owner = _triangles(cells)
        _, tri_area, _ = triangle_geometry(coords, cells)
        cell_area = np.bincount(owner, weights=tri_area, minlength=cells.shape[0])
    else:
        c_start, c_end = dm.getHeightStratum(0)
        cell_area = np.array([dm.computeCellGeometryFVM(c)[0] for c in range(c_start, c_end)])

    share = cell_area / cells.shape[1]
    area = np.zeros(npoints)
    for k in range(cells.shape[1]):
        area += np.bincount(cells[:, k], weights=share, minlength=npoints)
    return area


def nodal_gradient(values, tris, area, grad, npoints):
    r"""Area-weighted average of the cell gradients of a P1 field at each node.

    .. math::

        \mathbf{g}_i = \frac{\sum_{c \ni i} |c| \nabla h|_c}{\sum_{c \ni i} |c|}

    the lumped-mass L2 projection of :math:`\nabla h`, which is what Quagmire's
    nodal gradient on a triangulation gives; on a surface in 3-D it is the
    surface gradient. Rows of nodes whose cells are not all local are partial.
    """
    cell_grad = np.einsum("tk,tkd->td", values[tris], grad)
    weight = np.zeros(npoints)
    for k in range(3):
        weight += np.bincount(tris[:, k], weights=area, minlength=npoints)
    out = np.zeros((npoints, grad.shape[2]))
    for d in range(grad.shape[2]):
        for k in range(3):
            out[:, d] += np.bincount(tris[:, k], weights=area * cell_grad[:, d], minlength=npoints)
    return out / np.maximum(weight, 1.0e-300)[:, None]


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
    # "Centre") as well as faces; keep vertices as they are. A surface cut out
    # of a volume mesh (extract_surface) inherits the parent's boundary labels
    # on its CELLS (they were the parent's boundary faces); those are not
    # boundaries of the surface, so only faces of the mesh itself count.
    f_start, f_end = dm.getHeightStratum(1)
    is_vertex = (faces >= v_start) & (faces < v_end)
    is_face = (faces >= f_start) & (faces < f_end)
    vertices = faces[is_vertex]
    faces = faces[is_face & ~is_vertex]
    if faces.size:
        closure = closure_points(dm, faces, 0).ravel()
        vertices = np.concatenate((vertices, closure[closure >= 0]))

    return np.unique(offsets[vertices - v_start])
