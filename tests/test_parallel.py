"""Parallel invariance of quagmire3 on its own (no coupling): the same runs on 1, 2 and 4 ranks.

Each test launches ``parallel_case.py`` with ``mpiexec``, so the file runs in serial only:

* a landscape (flow routing, Yuan et al. erosion / deposition with uplift, hillslope creep) evolves
  to the same heights on every rank count, node by node, to the solvers' tolerances, and conserves
  sediment (eroded = deposited + leaving the surface) on each;
* a V-shaped valley with a single outflow node, whose main river crosses the partitions: the
  upstream area at the outlet is the area of the domain, :math:`LW`, on every rank count and with
  every flow solver (KSP with the topological or ILU block solve, and the cascade); the river's
  owners are reported, and the topological solve takes at least one iteration for each one.

A rank that holds no part of the surface is not tested.
"""

import numpy as np
import pytest
import underworld3 as uw

from _helpers import run_mpi
from parallel_case import VALLEY

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]

serial = pytest.mark.skipif(uw.mpi.size > 1, reason="spawns its own MPI runs")


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    path = tmp_path_factory.mktemp("parallel")
    results = {}
    for ranks in (1, 2, 4):
        out = path / f"ranks_{ranks}.npz"
        run_mpi(ranks, "parallel_case.py", str(out), timeout=300)      # ~15 s each with a cold JIT cache
        results[ranks] = dict(np.load(out))
        assert results[ranks]["ranks"] == ranks          # not N separate serial runs
    return results


@serial
def test_landscape_is_the_same_on_any_number_of_ranks(runs):
    one = runs[1]
    change = np.abs(one["h"] - one["h0"]).max()
    assert change > 1.0e-3                    # the run moved the surface (relief 0.4)
    for ranks, run in runs.items():
        eroded, deposited, leaving = run["budget"]
        # exact once the sediment sweeps converge (they stop at 1e-10 of the largest flux)
        assert abs(eroded - deposited - leaving) < 1.0e-8 * eroded
        assert np.allclose(run["c"], one["c"], rtol=0.0, atol=1.0e-12)        # the same nodes, matched
        # the solvers stop at relative residuals of 1e-10 (creep) and 1e-12 (flow): rank counts differ
        # by ~3e-10 of the change; ghost heights one rebuild out of date make it ~1e-2
        assert np.abs(run["h"] - one["h"]).max() < 1.0e-7 * change
        assert np.allclose(run["budget"], one["budget"], rtol=1.0e-9, atol=0.0)


@serial
def test_a_river_across_partitions_drains_the_whole_valley(runs):
    L, W = VALLEY
    for ranks, run in runs.items():
        c, area = run["vc"], run["area"]          # area: one row per flow solver
        outlet = (c[:, 0] < 1.0e-9) & (np.abs(c[:, 1] - 0.5 * W) < 1.0e-9)
        assert outlet.sum() == 1 and run["pits"] == 0
        # the flow KSPs stop at a residual of 1e-12; the cascade is exact
        assert np.allclose(area[:, outlet], L * W, rtol=1.0e-10, atol=0.0)
        assert np.allclose(c, runs[1]["vc"], rtol=0.0, atol=1.0e-12)
        assert np.allclose(area, runs[1]["area"], rtol=1.0e-10, atol=0.0)
        floor = np.abs(c[:, 1] - 0.5 * W) < 1.0e-9
        downstream = np.argsort(c[floor, 0])
        assert np.all(np.diff(area[0, floor][downstream]) < 0.0)       # the floor is the main river
        owners = np.unique(run["owner"][floor])
        assert owners.size >= {1: 1, 2: 2, 4: 3}[ranks]
        # the topological KSP: no fallback to the cascade, one exact solve in serial; in parallel at
        # least one iteration per partition the river enters, and fewer than the cascade's hops
        assert run["fallbacks"] == 0
        its = run["its"]
        assert its[0] == 1 if ranks == 1 else owners.size <= its[0] < its[2]
