"""Run the cases of test_parallel.py on any number of ranks and save the gathered results (rank 0).

    mpiexec -n N python parallel_case.py out.npz
"""

import sys

import numpy as np
import underworld3 as uw

from quagmire3 import ErosionDepositionPrecipitation, HillslopeDiffusion
from _helpers import abort_on_error, gsum, hex_points, point_surface, gather

VALLEY = (4.0, 0.8)       # L x W: long, so the partitions cut across it; W/2 is a row of the lattice


def landscape(steps=4, dt=0.2):
    """Erosion, deposition, uplift and creep of a tilted plane with a bump; heights before and after."""
    x, y = hex_points(2.0, 1.0, 0.04, jitter=0.5)
    # the plane is steeper than the bump's flanks: no pits, and no heights tied to round-off
    sp = point_surface(x, y, x < 1e-9, lambda x, y: 0.2 * x + 0.05 * y
                       + 0.05 * np.exp(-((x - 1.2) ** 2 + (y - 0.5) ** 2) / 0.1), downhill_neighbours=2)
    h0 = sp._graph_values(sp.topography).copy()
    X, Y = sp.mesh.X
    ed = ErosionDepositionPrecipitation(sp, precipitation=1.0 + 0.5 * Y, m=0.5, n=1.0, d=0.0,
                                        erodibility=0.05, G=0.5, uplift=1.0e-3 * sp.mask.sym[0])
    hill = HillslopeDiffusion(sp, diffusivity=1.0e-3)
    hill.solver.tolerance = 1.0e-10           # the default 1e-4 would hide differences between partitions
    for _ in range(steps):
        ed.solve(timestep=dt)
        hill.solve(timestep=dt)
    erosion, deposition = ed.update_rates()
    o = sp._owned
    budget = np.array([gsum((erosion * sp.area)[o]), gsum((deposition * sp.area)[o]), ed.sediment_to_outflow()])
    coords, h, h_start = gather(sp, sp.topography, h0)
    return coords, h, h_start, budget


def valley():
    """A V-shaped valley that drains through one node, (0, W/2); upstream areas and who owns each node."""
    L, W = VALLEY
    x, y = hex_points(L, W, 0.05)
    outlet = (x < 1e-9) & (np.abs(y - 0.5 * W) < 1e-9)
    sp = point_surface(x, y, outlet, lambda x, y: 0.1 * x + 0.3 * np.abs(y - 0.5 * W), downhill_neighbours=2)
    areas, iterations = [], []
    fallbacks = sp.flow_stats["fallbacks"]
    for method, pc in (("ksp", "topological"), ("ksp", "ilu"), ("cascade", "auto")):
        sp.flow_pc = pc
        a, its = sp.cumulative_flow(sp.area, return_iterations=True, method=method)
        areas.append(a)
        iterations.append(its)
    pits = sp.identify_global_low_points(ref_height=-1.0e300)
    coords, owner, *areas = gather(sp, np.full(sp.npoints, float(uw.mpi.rank)), *areas)
    # a failed KSP falls back to the cascade without an error
    return coords, owner, np.array(areas), np.array(iterations), pits, sp.flow_stats["fallbacks"] - fallbacks


if __name__ == "__main__":
    abort_on_error()
    out = {"ranks": uw.mpi.size}
    out["c"], out["h"], out["h0"], out["budget"] = landscape()
    out["vc"], out["owner"], out["area"], out["its"], out["pits"], out["fallbacks"] = valley()
    if uw.mpi.rank == 0:
        np.savez(sys.argv[1], **out)
