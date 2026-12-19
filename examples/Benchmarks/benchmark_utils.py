"""Helpers shared by the quagmire3 benchmarks: point sets, surfaces, gathered fields, error norms.

All functions are collective (call them on every rank); gathered arrays are the
same on every rank, ordered by coordinates.
"""

import os
import sys

import numpy as np

import underworld3 as uw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from quagmire3 import DelaunayMesh, Quagmire  # noqa: E402


FIG_DIR = "figures_benchmarks"


def fig_dir():
    if uw.mpi.rank == 0:
        os.makedirs(FIG_DIR, exist_ok=True)
    return FIG_DIR


# ------------------------------------------------------------------ point sets


def grid_points(L, W, dx, jitter=0.0, seed=1):
    """Points of a regular grid on [0, L] x [0, W] with spacing ~dx; interior points jittered by jitter*dx."""
    nx, ny = int(round(L / dx)), int(round(W / dx))
    x, y = np.meshgrid(np.linspace(0.0, L, nx + 1), np.linspace(0.0, W, ny + 1), indexing="ij")
    x, y = x.ravel(), y.ravel()
    if jitter > 0.0:
        rng = np.random.default_rng(seed)
        inside = (x > 0) & (x < L) & (y > 0) & (y < W)
        x[inside] += jitter * (L / nx) * rng.uniform(-0.5, 0.5, inside.sum())
        y[inside] += jitter * (W / ny) * rng.uniform(-0.5, 0.5, inside.sum())
    return x, y


def hex_points(L, W, dx, jitter=0.0, seed=1):
    """A hexagonal (equilateral-triangle) lattice on [0, L] x [0, W]: rows along x, spacing dx.

    Its Delaunay triangulation is unique and all nodal areas are equal, unlike a
    square grid, whose cocircular points give arbitrary diagonals. Row ends are
    clipped to the rectangle; interior points can be jittered by jitter*dx.
    """
    dy = dx * np.sqrt(3.0) / 2.0
    ny = int(round(W / dy))
    dy = W / ny
    xs, ys = [], []
    for j in range(ny + 1):
        offset = 0.5 * dx if j % 2 else 0.0
        x = np.arange(offset, L + 1.0e-9, dx)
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


def make_surface(x, y, outflow, height, downhill_neighbours=2, base_level=None, neighbour_rule="height"):
    """A Quagmire surface of points (x, y); ``outflow`` marks outflow points; ``height(x, y)`` (numpy)."""
    mesh = DelaunayMesh(x, y, on_boundary=np.asarray(outflow, dtype=bool), boundary_name="Outflow")
    sp = Quagmire(mesh, downhill_neighbours=downhill_neighbours, base_level=base_level,
                  neighbour_rule=neighbour_rule)
    c = np.asarray(sp.topography.coords)
    sp.set_topography(height(c[:, 0], c[:, 1]))
    return sp


def owned(sp, values_graph):
    return np.asarray(values_graph)[sp._owned]


def gather(sp, *fields):
    """Coordinates and fields (graph-local arrays or P1 MeshVariables) of all nodes, sorted by coordinates."""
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


def outflow_mask(sp):
    """Graph-local boolean: outflow (boundary) nodes."""
    return ~np.asarray(sp._boundary_mask, dtype=bool)


def sink_conservation(sp):
    """|area arriving at sinks / total area - 1|: sinks are nodes that are their own lowest receiver."""
    nodes = np.arange(sp.npoints)
    sinks = sp._owned[sp.down_neighbour[1][sp._owned] == sp._owned]
    arriving = float(np.sum(sp._graph_values(sp.upstream_area)[sinks]))
    total = float(np.sum(np.asarray(sp.area)[sp._owned]))
    if uw.mpi.size > 1:
        arriving, total = uw.mpi.comm.allreduce(arriving), uw.mpi.comm.allreduce(total)
    return abs(arriving / total - 1.0)


def contour_flux(sp, distance, position, level, bins):
    """Flux (upstream area) crossing the contour ``distance == level``, binned by ``position``.

    ``distance(coords)`` decreases along the flow (the crossing is i -> j with
    d_i > level >= d_j); ``position(coords)`` places the crossing along the
    contour (linear interpolation along the edge). Every receiver edge carries
    ``A_i * weight``. Returns the flux in each bin of ``bins`` (all ranks).
    """
    A = sp._graph_values(sp.upstream_area)
    coords = np.asarray(sp.coords)
    d = distance(coords)
    flux = np.zeros(len(bins) - 1)
    for k in range(sp.downhill_neighbours):
        j = sp.down_neighbour[k + 1][sp._owned]
        i = sp._owned
        cross = (j != i) & (d[i] > level) & (d[j] <= level)
        i, j = i[cross], j[cross]
        t = (d[i] - level) / (d[i] - d[j])
        where = position(coords[i] + t[:, None] * (coords[j] - coords[i]))
        flux += np.histogram(where, bins=bins, weights=A[i] * sp.down_weights[k][i])[0]
    if uw.mpi.size > 1:
        flux = uw.mpi.comm.allreduce(flux)
    return flux


def cumulative_flux_distance(flux, exact):
    """Largest gap between the numerical and analytic cumulative flux along the contour, / total flux.

    A Kolmogorov-Smirnov distance: 0 when the flux crosses the contour where the
    analytic flow lines do; flow gathered into false channels shows up as steps.
    Use many fine bins (the result does not depend on them once they are finer
    than the mesh).
    """
    F, E = np.cumsum(flux), np.cumsum(exact)
    return float(np.max(np.abs(F - E)) / E[-1])


def drainage_fraction(sp, target, exits, tolerance=1.0e-12, max_sweeps=None):
    r"""Fraction of each node's water that leaves the surface through the ``target`` nodes.

    ``target`` and ``exits`` are graph-local booleans (``target`` within ``exits``).
    Water leaves at the first ``exits`` node it reaches; elsewhere
    :math:`f_i = \sum_k w_{ik} f_{r_k(i)}` over the receivers :math:`r_k` and the
    routing weights :math:`w_{ik}` (``sp.down_weights``), i.e. :math:`f = \mathbf{D}^T f`
    away from the exits. With one receiver this is the catchment indicator of the
    target; with several it is a fuzzy catchment. Jacobi sweeps up the network.
    """
    exits = np.asarray(exits, dtype=bool)
    value = np.asarray(target, dtype=bool).astype(float)
    f = value.copy()
    sweeps = max_sweeps or 10 * sp.npoints + 10
    for _ in range(sweeps):
        new = np.zeros(sp.npoints)
        for k in range(sp.downhill_neighbours):
            new += sp.down_weights[k] * f[sp.down_neighbour[k + 1]]
        new = sp._sync(np.where(exits, value, new))
        change = float(np.max(np.abs(new - f), initial=0.0))
        if uw.mpi.size > 1:
            from mpi4py import MPI
            change = uw.mpi.comm.allreduce(change, op=MPI.MAX)
        f = new
        if change < tolerance:
            break
    return f


def raster_rgb(c, colours, weights, extent, n=500, inside=None):
    """Blend node colours onto white: pixel = 1 - sum_k weight_k (1 - colour_k), nearest node.

    ``colours`` (N, 3) and ``weights`` (N,) per node, or (K, 3) and (K, N) for K
    overlapping layers. Pixels where ``inside(x, y)`` is False are left blank (NaN alpha).
    """
    from scipy.spatial import cKDTree
    x0, x1, y0, y1 = extent
    X, Y = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
    nearest = cKDTree(c).query(np.column_stack((X.ravel(), Y.ravel())))[1]
    colours, weights = np.asarray(colours, float), np.asarray(weights, float)
    if weights.ndim == 1:
        darkness = weights[nearest, None] * (1.0 - colours[nearest])
    else:
        darkness = np.einsum("kp,kc->pc", weights[:, nearest], 1.0 - colours)
    rgba = np.ones((n * n, 4))
    rgba[:, :3] = np.clip(1.0 - darkness, 0.0, 1.0)
    if inside is not None:
        rgba[~inside(X.ravel(), Y.ravel()), 3] = 0.0
    return rgba.reshape(n, n, 4)


# ------------------------------------------------------------------ errors


def rel_errors(numerical, exact):
    """(mean |rel err|, RMS rel err, max |rel err|)."""
    rel = (np.asarray(numerical) - np.asarray(exact)) / np.abs(np.asarray(exact))
    return float(np.mean(np.abs(rel))), float(np.sqrt(np.mean(rel**2))), float(np.max(np.abs(rel)))


def order_of_convergence(h, err):
    """Least-squares slope of log(err) against log(h)."""
    h, err = np.asarray(h, float), np.asarray(err, float)
    return float(np.polyfit(np.log(h), np.log(err), 1)[0])


def print_table(header, rows):
    if uw.mpi.rank != 0:
        return
    widths = [max(len(str(h)), *(len(f"{r[i]}") for r in rows)) for i, h in enumerate(header)]
    line = "  ".join(f"{h:>{w}}" for h, w in zip(header, widths))
    print(line)
    print("-" * len(line))
    for r in rows:
        print("  ".join(f"{v:>{w}}" for v, w in zip(r, widths)))
