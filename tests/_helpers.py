"""Helpers shared by the tests: global reductions, point sets, surfaces, gathered fields, MPI runs.

All functions are collective (call them on every rank), except ``run_mpi`` (serial tests only).
"""

import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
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


def volume(sp):
    """The volume under the topography, ∫ h dA (nodal areas)."""
    return gsum(sp._graph_values(sp.topography)[sp._owned] * sp.area[sp._owned])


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


# ------------------------------------------------------------------ MPI runs

HERE = os.path.dirname(os.path.abspath(__file__))


def mpiexec():
    """The launcher of this Python's MPI, else the first on the PATH; None without one."""
    # an mpiexec from another MPI on the PATH would start N separate serial runs
    beside = os.path.join(os.path.dirname(sys.executable), "mpiexec")
    return beside if os.access(beside, os.X_OK) else shutil.which("mpiexec") or shutil.which("mpirun")


# Open MPI 5 refuses more ranks than cores without the PRTE setting (Open MPI 4 reads the OMPI one);
# MPICH ignores both.
OVERSUBSCRIBE = {"PRTE_MCA_rmaps_default_mapping_policy": ":oversubscribe",
                 "OMPI_MCA_rmaps_base_oversubscribe": "1"}


def run_mpi(ranks, script, *args, timeout=1200):
    """Run ``tests/<script> args`` on ``ranks`` processes; skips the test without mpiexec."""
    launcher = mpiexec()
    if launcher is None:
        pytest.skip("no mpiexec")
    # the script imports quagmire3 from src/, as conftest arranges for pytest
    path = os.pathsep.join(filter(None, (os.path.join(HERE, "..", "src"), os.environ.get("PYTHONPATH"))))
    try:
        run = subprocess.run([launcher, "-n", str(ranks), sys.executable, os.path.join(HERE, script), *args],
                             capture_output=True, text=True, timeout=timeout,
                             env={**os.environ, **OVERSUBSCRIBE, "UW_NO_USAGE_METRICS": "1", "PYTHONPATH": path})
    except subprocess.TimeoutExpired as e:
        stderr = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        pytest.fail(f"{script} on {ranks} ranks did not finish in {timeout} s:\n{stderr[-3000:]}")
    assert run.returncode == 0, run.stderr[-3000:]


def abort_on_error():
    """In a script run by ``run_mpi``: an exception on one rank aborts all of them.

    Otherwise the other ranks wait in their next collective until ``run_mpi`` times out.
    """
    def hook(kind, value, tb):
        sys.__excepthook__(kind, value, tb)
        sys.stderr.flush()
        uw.mpi.comm.Abort(1)
    sys.excepthook = hook
