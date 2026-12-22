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
==============================  =========================================================

Run with ``pytest tests/`` or ``mpiexec -n 2 pytest tests/``.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for path in (os.path.join(HERE, "..", "src"), HERE):
    if path not in sys.path:
        sys.path.insert(0, path)


def pytest_configure(config):
    for marker in ("level_1", "level_2", "level_3", "tier_a", "tier_b", "tier_c"):
        config.addinivalue_line("markers", f"{marker}: underworld3 test classification")
    config.addinivalue_line("markers", "serial: runs on one process only (skipped in parallel)")
