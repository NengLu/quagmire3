"""Helpers shared by the tests: global reductions, point sets, surfaces, gathered fields.

All functions are collective (call them on every rank).
"""

import numpy as np
import underworld3 as uw

from quagmire3 import DelaunayMesh, Quagmire


# ------------------------------------------------------------------ reductions

def gsum(values):
    return uw.mpi.comm.allreduce(float(np.sum(values)))


def gmax(value):
    from mpi4py import MPI
    return uw.mpi.comm.allreduce(float(np.max(value, initial=-np.inf)), op=MPI.MAX)


def shared_path(tmp_path):
    """One temporary directory for all ranks."""
    return uw.mpi.comm.bcast(str(tmp_path) if uw.mpi.rank == 0 else None, root=0)


# ------------------------------------------------------------------ point sets

def hex_points(L, W, dx, jitter=0.0, seed=1):
    """A hexagonal lattice on [0, L] x [0, W] (rows along x, spacing dx); interior points jittered by jitter*dx."""
    dy = dx * np.sqrt(3.0) / 2.0
    ny = int(round(W / dy))
    dy = W / ny
    xs, ys = [], []
    for j in range(ny + 1):
        x = np.arange(0.5 * dx if j % 2 else 0.0, L + 1.0e-9, dx)
        if x[0] > 1.0e-12:
            x = np.concatenate(([0.0], x))
        if L - x[-1] > 1.0e-9:
            x = np.concatenate((x, [L]))
        xs.append(x)
        ys.append(np.full(x.size, j * dy))
    x, y = np.concatenate(xs), np.concatenate(ys)
    if jitter > 0.0:
        rng = np.random.default_rng(seed)
        inside = (x > 0) & (x < L) & (y > 0) & (y < W)
        x[inside] += jitter * dx * rng.uniform(-0.5, 0.5, inside.sum())
        y[inside] += jitter * dy * rng.uniform(-0.5, 0.5, inside.sum())
    return x, y


def disc_points(R, dx, jitter=0.0, seed=1):
    """Points on concentric rings of a disc of radius R, spacing ~dx; the centre is point 0."""
    rings = int(round(R / dx))
    xs, ys = [np.zeros(1)], [np.zeros(1)]
    rng = np.random.default_rng(seed)
    for k in range(1, rings + 1):
        r = R * k / rings
        n = max(6, int(round(2.0 * np.pi * r / dx)))
        theta = 2.0 * np.pi * (np.arange(n) + 0.5 * (k % 2)) / n
        if jitter > 0.0 and k < rings:
            r = r + jitter * dx * rng.uniform(-0.5, 0.5, n)
            theta = theta + jitter * (dx / max(r.mean(), dx)) * rng.uniform(-0.5, 0.5, n)
        xs.append(r * np.cos(theta))
        ys.append(r * np.sin(theta))
    return np.concatenate(xs), np.concatenate(ys)


# ------------------------------------------------------------------ surfaces

def point_surface(x, y, outflow, height=None, **kwargs):
    """A Quagmire surface on the points (x, y), with the ``outflow`` points as its "Outflow" boundary.

    ``height(x, y)`` (numpy) sets the topography; ``kwargs`` go to ``Quagmire``.
    """
    mesh = DelaunayMesh(x, y, on_boundary=np.asarray(outflow, dtype=bool), boundary_name="Outflow")
    sp = Quagmire(mesh, **kwargs)
    if height is not None:
        c = np.asarray(sp.topography.coords)
        sp.set_topography(height(c[:, 0], c[:, 1]))
    return sp


def disc_surface(height, R=1.0, dx=0.05, jitter=0.5, **kwargs):
    """A point-cloud disc whose rim is the outflow boundary."""
    x, y = disc_points(R, dx, jitter=jitter)
    return point_surface(x, y, np.hypot(x, y) > R - 1e-9, height, **kwargs)


def noise(sp, amplitude=1.0):
    """A deterministic random field (a hash of the coordinates: the same on any number of ranks), 0 on outflow nodes."""
    xy = np.asarray(sp.topography.coords)
    r = np.mod(np.sin(12.9898 * xy[:, 0] / 500 + 78.233 * xy[:, 1] / 500) * 43758.5453, 1.0)
    return amplitude * r * sp.mask.array[:, 0, 0]


def fill_pits(sp, passes=50):
    """Swamp-fill every closed depression; returns the number of passes."""
    for k in range(passes):
        if sp.identify_global_low_points(ref_height=-1.0e300) == 0:
            return k
        sp.low_points_swamp_fill(ref_height=-1.0e300)
    return passes


def gather(sp, *fields):
    """Coordinates and fields (graph arrays or P1 MeshVariables) of all nodes, sorted by coordinates (every rank)."""
    coords = np.asarray(sp.coords)[sp._owned]
    arrays = []
    for f in fields:
        g = sp._graph_values(f) if isinstance(f, uw.discretisation.MeshVariable) else np.asarray(f)
        arrays.append(g[sp._owned])
    if uw.mpi.size > 1:
        coords = np.vstack(uw.mpi.comm.allgather(coords))
        arrays = [np.concatenate(uw.mpi.comm.allgather(a)) for a in arrays]
    order = np.lexsort(np.round(coords, 10).T[::-1])
    return (coords[order],) + tuple(a[order] for a in arrays)
