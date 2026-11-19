r"""Parallel interpolation of surface-process fields at arbitrary points.

:class:`SurfaceInterpolator` evaluates a P1 field of a :class:`uwsp.Quagmire`
surface at a set of query points held by every rank (SP nodes moved back along
the velocity, the top nodes of the tectonic mesh, particles, ...). It is the
S -> T transfer of the coupling and the interpolation step of the
semi-Lagrangian advection.

Algorithm (built once per set of query points, then reused):

1. Every rank publishes the bounding box of its local surface cells (the
   1-cell-overlap graph of :class:`Quagmire`, so cells around every owned node
   are local).
2. Each query point is sent to the ranks whose box contains it (or to the
   nearest box if none does: points outside the surface are clamped to it).
3. The receiving rank finds the cell that contains the point (barycentric
   coordinates; on the sphere, of the ray from the centre through the point)
   and returns a score: the smallest barycentric coordinate, >= 0 inside.
4. The requesting rank keeps the best score (ties: the lowest rank), so the
   answer is the same whatever the partition, and tells the ranks which
   points they evaluate.
5. :meth:`SurfaceInterpolator.apply` then costs one exchange: each rank
   evaluates its points with the stored vertices and weights, and sends the
   values back in the order of the query.

Inside the surface the result is the linear (P1) interpolant, which does not
depend on the partition, so the interpolation is identical on any number of
ranks up to round-off. Outside it the weights are clipped to the nearest
point of the nearest cell.

``geometry="box"`` uses the first two coordinates (x, y); ``"sphere"`` uses the
direction of the points (unit vectors), so query points may be at any radius.
"""

import numpy as np
from scipy.spatial import cKDTree

import underworld3 as uw


def _comm():
    return uw.mpi.comm


def unit_vectors(points):
    points = np.asarray(points, dtype=float)
    norm = np.linalg.norm(points, axis=1)
    norm[norm == 0.0] = 1.0
    return points / norm[:, None]


def _barycentric_box(p, a, b, c):
    """Barycentric coordinates of 2-D points p in triangles (a, b, c); arrays (n, 2)."""
    v0, v1, v2 = b - a, c - a, p - a
    d00 = np.einsum("ij,ij->i", v0, v0)
    d01 = np.einsum("ij,ij->i", v0, v1)
    d11 = np.einsum("ij,ij->i", v1, v1)
    d20 = np.einsum("ij,ij->i", v2, v0)
    d21 = np.einsum("ij,ij->i", v2, v1)
    denom = d00 * d11 - d01 * d01
    denom = np.where(np.abs(denom) > 0.0, denom, 1.0e-300)
    l1 = (d11 * d20 - d01 * d21) / denom
    l2 = (d00 * d21 - d01 * d20) / denom
    return np.column_stack((1.0 - l1 - l2, l1, l2))


def _barycentric_sphere(p, a, b, c):
    """Barycentric coordinates of the ray through unit vectors p in triangles (a, b, c) (3-D).

    Solves p = s (l0 a + l1 b + l2 c) with l0 + l1 + l2 = 1 (gnomonic projection
    onto the plane of the triangle). Points on the far side of the sphere get
    a large negative score.
    """
    m = np.stack((a, b, c), axis=2)                     # (n, 3, 3): columns a, b, c
    det = np.linalg.det(m)
    ok = np.abs(det) > 1.0e-300
    lam = np.full((p.shape[0], 3), -1.0e30)
    if np.any(ok):
        sol = np.linalg.solve(m[ok], p[ok][:, :, None])[:, :, 0]
        total = sol.sum(axis=1)
        good = total > 0.0                              # same hemisphere as the triangle
        sol[good] /= total[good, None]
        sol[~good] = -1.0e30
        lam[ok] = sol
    return lam


class _LocalLocator:
    """Point location in the local cells of a Quagmire graph."""

    def __init__(self, sp, geometry, candidates=8):
        self.geometry = geometry
        cells = np.asarray(sp._cells, dtype=np.int64)
        cells = cells[(cells >= 0).all(axis=1)] if cells.size else cells.reshape(0, 3)
        self.cells = cells
        coords = np.asarray(sp.coords, dtype=float)
        self.coords = unit_vectors(coords) if geometry == "sphere" else coords[:, :2]
        if cells.shape[0]:
            self.centroids = self.coords[cells].mean(axis=1)
            self.tree = cKDTree(self.centroids)
        else:
            self.centroids = np.zeros((0, self.coords.shape[1]))
            self.tree = None
        self.k = int(min(candidates, max(cells.shape[0], 1)))

    def bounding_box(self):
        dim = self.coords.shape[1]
        if not self.cells.shape[0]:
            return np.full(2 * dim, np.nan)
        used = self.coords[np.unique(self.cells)]
        lo, hi = used.min(axis=0), used.max(axis=0)
        pad = 1.0e-9 * max(1.0, float(np.abs(used).max()))
        return np.concatenate((lo - pad, hi + pad))

    def locate(self, points):
        """Best cell, its barycentric weights and its score for each point."""
        n = points.shape[0]
        verts = np.zeros((n, 3), dtype=np.int64)
        weights = np.zeros((n, 3))
        score = np.full(n, -np.inf)
        if n == 0 or self.tree is None:
            return verts, weights, score
        if self.geometry == "sphere":
            points = unit_vectors(points)
        else:
            points = points[:, :2]
        _, near = self.tree.query(points, k=self.k)
        near = np.asarray(near).reshape(n, -1)
        best_lam = np.zeros((n, 3))
        best_cell = np.zeros(n, dtype=np.int64)
        for j in range(near.shape[1]):
            cell = near[:, j]
            tri = self.cells[cell]
            a, b, c = (self.coords[tri[:, k]] for k in range(3))
            if self.geometry == "sphere":
                lam = _barycentric_sphere(points, a, b, c)
            else:
                lam = _barycentric_box(points, a, b, c)
            s = lam.min(axis=1)
            better = s > score
            score[better] = s[better]
            best_lam[better] = lam[better]
            best_cell[better] = cell[better]
        clipped = np.clip(best_lam, 0.0, None)
        total = clipped.sum(axis=1)
        clipped[total <= 0.0] = 1.0 / 3.0
        total[total <= 0.0] = 1.0
        weights = clipped / total[:, None]
        verts = self.cells[best_cell]
        return verts, weights, score


class SurfaceInterpolator:
    """Interpolate graph-local P1 values of ``sp`` at ``points`` (this rank's query points).

    Parameters
    ----------
    sp : uwsp.Quagmire
        The surface whose fields are interpolated.
    points : ndarray (n, cdim)
        Query points of this rank (any number, including 0, on any rank).
    geometry : "box" | "sphere"
    locator : _LocalLocator, optional
        Reuse a locator built for the same ``sp`` (saves the k-d tree).

    Every rank must construct and :meth:`apply` together (collective).
    """

    def __init__(self, sp, points, geometry="box", locator=None):
        if geometry not in ("box", "sphere"):
            raise ValueError(f"geometry must be 'box' or 'sphere', got {geometry!r}")
        comm = _comm()
        self.sp = sp
        self.geometry = geometry
        self.locator = locator if locator is not None else _LocalLocator(sp, geometry)
        points = np.asarray(points, dtype=float)
        if points.ndim != 2:
            points = points.reshape(-1, 3 if geometry == "sphere" else 2)
        self.n = points.shape[0]
        # the coordinates that matter: (x, y) in a box, the direction on a sphere
        points = unit_vectors(points) if geometry == "sphere" else points[:, :2]
        points = np.ascontiguousarray(points).reshape(self.n, 3 if geometry == "sphere" else 2)
        size = comm.size

        if size == 1:
            verts, weights, score = self.locator.locate(points)
            self._serial = (verts, weights)
            self.outside = score < -1.0e-8
            return
        self._serial = None

        boxes = np.array(comm.allgather(self.locator.bounding_box()))      # (size, 2*dim)
        q = points
        dim = q.shape[1]
        lo, hi = boxes[:, :dim], boxes[:, dim:]
        valid = ~np.isnan(lo).any(axis=1)

        send_index = [[] for _ in range(size)]
        if self.n:
            inside = np.ones((self.n, size), dtype=bool)
            for d in range(dim):
                inside &= (q[:, d][:, None] >= lo[None, :, d]) & (q[:, d][:, None] <= hi[None, :, d])
            inside &= valid[None, :]
            # points in no box go to the nearest box (clamped to the surface)
            none = ~inside.any(axis=1)
            if np.any(none):
                gap = np.maximum(lo[None, :, :] - q[none][:, None, :], 0.0) + \
                    np.maximum(q[none][:, None, :] - hi[None, :, :], 0.0)
                dist = np.where(valid[None, :], np.linalg.norm(gap, axis=2), np.inf)
                nearest = np.argmin(dist, axis=1)
                inside[np.where(none)[0], nearest] = True
            for r in range(size):
                send_index[r] = np.where(inside[:, r])[0]
        send_index = [np.asarray(s, dtype=np.int64) for s in send_index]

        received = comm.alltoall([points[s] for s in send_index])
        located = [self.locator.locate(np.asarray(p).reshape(-1, points.shape[1]) if len(p)
                                       else np.zeros((0, points.shape[1])))
                   for p in received]
        scores = comm.alltoall([loc[2] for loc in located])

        best_score = np.full(self.n, -np.inf)
        best_rank = np.full(self.n, -1, dtype=np.int64)
        for r in range(size):                      # ascending rank: ties keep the lowest rank
            s = np.asarray(scores[r])
            if s.size:
                idx = send_index[r]
                better = s > best_score[idx] + 1.0e-12
                best_score[idx[better]] = s[better]
                best_rank[idx[better]] = r
        self.outside = best_score < -1.0e-8

        # tell each rank which of the points it received it must evaluate
        chosen = comm.alltoall([best_rank[send_index[r]] == r for r in range(size)])
        self._eval = []
        for r in range(size):
            keep = np.asarray(chosen[r], dtype=bool)
            verts, weights, _ = located[r]
            self._eval.append((verts[keep], weights[keep]))
        self._recv_index = [send_index[r][best_rank[send_index[r]] == r] for r in range(size)]

    def apply(self, values):
        """Interpolated values at this rank's query points; ``values`` is graph-local (with ghosts)."""
        values = np.asarray(values, dtype=float)
        if self._serial is not None:
            verts, weights = self._serial
            return (values[verts] * weights).sum(axis=1) if self.n else np.zeros(0)
        comm = _comm()
        out = comm.alltoall([(values[v] * w).sum(axis=1) if len(v) else np.zeros(0)
                             for v, w in self._eval])
        result = np.zeros(self.n)
        for r in range(comm.size):
            if len(self._recv_index[r]):
                result[self._recv_index[r]] = out[r]
        return result

    def apply_variable(self, variable):
        """Interpolate a P1 scalar MeshVariable of the surface mesh."""
        return self.apply(self.sp._graph_values(variable))
