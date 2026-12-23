"""Helpers shared by the numerical benchmarks N1-N5.

Re-exports the point sets, surfaces and gathers of ``../2_Benchmarks_Analytic/benchmark_utils.py``
and adds the global sums these benchmarks need. All functions are collective.
"""

import os
import sys

import numpy as np
import underworld3 as uw

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, os.path.join(HERE, "..", "2_Benchmarks_Analytic"))
from benchmark_utils import (hex_points, make_surface, gather, print_table,   # noqa: E402,F401
                             order_of_convergence, rel_errors)

FIG_DIR = os.path.join(HERE, "figures")


def fig_dir():
    if uw.mpi.rank == 0:
        os.makedirs(FIG_DIR, exist_ok=True)
    return FIG_DIR


def gsum(values):
    """Sum over the owned values of every rank."""
    local = float(np.sum(values))
    return uw.mpi.comm.allreduce(local) if uw.mpi.size > 1 else local


def gmax(values):
    from mpi4py import MPI
    local = float(np.max(values, initial=-np.inf))
    return uw.mpi.comm.allreduce(local, op=MPI.MAX) if uw.mpi.size > 1 else local


def heights(sp):
    """Owned graph heights (a copy)."""
    return sp._graph_values(sp.topography)[sp._owned].copy()


def volume(sp):
    """Volume under the surface: sum of h times the nodal area, owned nodes, all ranks."""
    return gsum(sp._graph_values(sp.topography)[sp._owned] * np.asarray(sp.area)[sp._owned])


def check(name, value, limit):
    """Print one PASS / FAIL line and return whether it passed."""
    ok = bool(value <= limit)
    uw.pprint(f"  [{'PASS' if ok else 'FAIL'}] {name}: {value:.2e} (limit {limit:.0e})")
    return ok
