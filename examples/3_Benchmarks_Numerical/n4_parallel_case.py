"""The landscape run of N4, on however many ranks it is started with.

    mpirun -np 4 python n4_parallel_case.py out.npz [steps] [hillslope solver tolerance]

Uplift, precipitation-dependent stream power with deposition and hillslope creep on a
jittered hexagonal mesh; rank 0 writes the gathered fields (sorted by coordinates) to out.npz.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import underworld3 as uw

from numerical_utils import hex_points, make_surface, gather
from quagmire3 import ErosionDepositionPrecipitation, HillslopeDiffusion

out = sys.argv[1]
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 100
tolerance = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0e-10     # of the hillslope solve
U, DT = 1.0e-3, 2.0

x, y = hex_points(1.0, 0.5, 0.02, jitter=0.5)
sp = make_surface(x, y, x < 1e-9, lambda x, y: 0.05 * x + 0.003 * np.sin(23 * x) * np.cos(13 * y),
                  downhill_neighbours=2, neighbour_rule="slope")
X, Y = sp.mesh.X
ed = ErosionDepositionPrecipitation(sp, precipitation=1.0 + 0.5 * Y, m=0.5, n=1.0, d=0.0, erodibility=0.05,
                                    G=0.5, uplift=U * sp.mask.sym[0])
hill = HillslopeDiffusion(sp, diffusivity=1.0e-5)
hill.solver.tolerance = tolerance
for _ in range(steps):
    ed.solve(timestep=DT)
    hill.solve(timestep=DT)
ed.update_rates()
c, h, Q, Qs, E = gather(sp, sp.topography, ed.discharge, ed.sediment_flux, ed.erosion_rate)
if uw.mpi.rank == 0:
    np.savez(out, c=c, h=h, Q=Q, Qs=Qs, E=E, ranks=uw.mpi.size, steps=steps,
             q_out=ed.sediment_to_outflow())
else:
    ed.sediment_to_outflow()
