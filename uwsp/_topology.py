"""Quagmire's node-graph layout and its ``ntriw``.

The vertex graph itself (cells, edges, areas, gradients, boundary vertices) is
underworld3's :class:`underworld3.discretisation.MeshTopology`.
"""

import numpy as np
from petsc4py import PETSc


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
