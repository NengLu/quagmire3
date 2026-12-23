"""pytest set-up for the quagmire3 tests: ``src/`` and ``tests/`` on the path, and the markers.

The suite follows the steps of the package:

==============================  =========================================================
``test_import.py``              the package, its six modules, the names at the top
``test_mesh.py``                building surfaces (boxes, point clouds, spheres), writing
                                and reloading them, the mesh helpers
``test_points.py``              meshes through scattered points, in the plane and on a sphere
``test_topology.py``            the vertex graph of a mesh: areas, gradients, boundaries, overlap
``test_units_geo.py``           physical units and map projections
``test_flow.py``                flow routing: drainage, upstream integrals, solvers,
                                receivers, catchments, pit filling, smoothing
``test_surface_processes.py``   fluvial erosion / deposition and hillslope diffusion
``test_analysis.py``            reading output, river networks, basins, sediment budgets,
                                and the figures
``test_coupling.py``            coupling with uw3 tectonics (aliases of
                                ``underworld3.coupling.lem``)
``test_parallel.py``            a standalone run on 1, 2 and 4 ranks; a river across ranks
                                (launches ``parallel_case.py``)
``test_benchmarks.py``          known answers: convergence rate, spherical harmonics,
                                stream power with n != 1, budgets over 100 steps
==============================  =========================================================

Run with ``scripts/test.sh`` (each file in its own process; ``--p 2`` adds a 2-rank run).
Every test needs one level (1 quick, 2 integration, 3 physics) and one tier (a trusted,
b validated, c reported but never gating), as in underworld3.
"""

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
for path in (os.path.join(HERE, "..", "src"), HERE):
    if path not in sys.path:
        sys.path.insert(0, path)


LEVELS = ("level_1", "level_2", "level_3")
TIERS = ("tier_a", "tier_b", "tier_c")


def pytest_configure(config):
    for marker in LEVELS + TIERS:
        config.addinivalue_line("markers", f"{marker}: underworld3 test classification")
    config.addinivalue_line("markers", "serial: runs on one process only (skipped in parallel)")


def pytest_collection_modifyitems(config, items):
    """Every test needs exactly one level and one tier: test.sh selects on them."""
    bad = []
    for item in items:
        names = {m.name for m in item.iter_markers()}
        if len(names & set(LEVELS)) != 1 or len(names & set(TIERS)) != 1:
            bad.append(item.nodeid)
    if bad:
        raise pytest.UsageError("tests need one level_* and one tier_* marker:\n  " + "\n  ".join(bad))
