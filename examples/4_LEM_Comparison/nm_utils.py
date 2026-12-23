"""Helpers for the cross-model benchmarks (quagmire3 vs fastscapelib / Landlab / analytic).

Serial only: the reference codes run on one process, and the comparisons map
nodes one-to-one.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "2_Benchmarks_Analytic"))
from benchmark_utils import (hex_points, disc_points, make_surface, gather, print_table,   # noqa: E402,F401
                             order_of_convergence)

import fastscapelib as fs   # noqa: E402

CORE, FIXED = int(fs.NodeStatus.CORE.value), int(fs.NodeStatus.FIXED_VALUE.value)
FIG_DIR = os.path.join(HERE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def raster_points(nx, ny, dx):
    """Node coordinates of an nx x ny raster (row-major, like fastscapelib: index = row * nx + col)."""
    x = np.arange(nx) * dx
    y = np.arange(ny) * dx
    X, Y = np.meshgrid(x, y)            # shape (ny, nx)
    return X.ravel(), Y.ravel()


def quagmire3_on_points(x, y, outflow, height, **kw):
    """A quagmire3 surface on the given points; returns (sp, order) where ``order[k]`` is the graph node of point k."""
    sp = make_surface(x, y, outflow, height, **kw)
    c = np.asarray(sp.coords)
    from scipy.spatial import cKDTree
    d, order = cKDTree(c).query(np.column_stack((x, y)))
    assert np.max(d) < 1e-6 * (np.ptp(x) + np.ptp(y)), "point lost in the mesh"
    return sp, order


def fs_trimesh_like(sp):
    """A fastscapelib TriMesh on exactly the triangles of a quagmire3 surface (graph node order)."""
    status = np.where(np.asarray(sp.bmask), CORE, FIXED).astype(np.uint8)
    return fs.TriMesh(np.ascontiguousarray(np.asarray(sp.coords)[:, :2], dtype=float),
                      np.ascontiguousarray(np.asarray(sp.simplices), dtype=np.uint64),
                      status)


def core_mask(grid):
    """Boolean CORE mask of a fastscapelib grid (nodes_status returns integer codes)."""
    status = grid.nodes_status() if callable(grid.nodes_status) else grid.nodes_status
    return np.asarray(status) == CORE


def fill_pits(sp, passes=50):
    """Swamp-fill closed depressions (quagmire3 has no in-routing sink resolver); returns the number of passes."""
    for k in range(passes):
        if sp.identify_global_low_points(ref_height=-1.0e300) == 0:
            return k
        sp.low_points_swamp_fill(ref_height=-1.0e300)
    return passes


class Timer:
    def __init__(self):
        self.total = 0.0

    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.total += time.perf_counter() - self.t


def steady_state_law(A, S, mask=None):
    """Least-squares fit log S = log k_s - theta log A; returns (k_s, theta)."""
    keep = (A > 0) & (S > 0) if mask is None else mask & (A > 0) & (S > 0)
    p = np.polyfit(np.log(A[keep]), np.log(S[keep]), 1)
    return float(np.exp(p[1])), float(-p[0])


def hypsometry(h, n=101):
    """Fraction of area above each relative height (h normalised to [0, 1])."""
    z = (h - h.min()) / max(np.ptp(h), 1e-30)
    levels = np.linspace(0, 1, n)
    return levels, np.array([np.mean(z >= l) for l in levels])
