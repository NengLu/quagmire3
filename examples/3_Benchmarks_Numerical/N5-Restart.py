# %% [markdown]
# # N5. Restart: N steps, write, read, M more steps = N + M steps straight through
#
# Long runs are stopped and restarted. A restart must give the run that never stopped. We
# compare
#
# - **straight:** $N + M$ steps in one go;
# - **restart:** $N$ steps, `mesh.write_timestep` of the topography to `output_N5/`, then a new
#   mesh and surface built from the same points, the topography read back with
#   `read_timestep`, new process objects, and $M$ more steps.
#
# The model is uplift, stream power with deposition ($G = 0.5$) and hillslope creep, $N = M = 50$.
# Two hillslope schemes:
#
# - `order=1` (BDF1, the default): the step depends only on the current topography, so the
#   restart must agree to the solver tolerance;
# - `order=2` (BDF2): the step also uses the previous topography, which the file does not hold.
#   The first step after the restart is then a BDF1 step. The runs differ by a small, but
#   not round-off, amount after that step, and the difference then grows: channels compete for
#   drainage area, so a small change in height moves a divide and the change in area feeds back
#   into erosion. **To restart BDF2 exactly, write the previous step too.**

# %%
import os
import sys

sys.path.insert(0, os.getcwd())
import numpy as np
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import underworld3 as uw

from numerical_utils import hex_points, make_surface, gather, print_table, fig_dir, check
from quagmire3 import ErosionDepositionPrecipitation, HillslopeDiffusion

N, M = 50, 50
U, DT = 1.0e-3, 2.0
OUT = "output_N5"
if uw.mpi.rank == 0:
    os.makedirs(OUT, exist_ok=True)
uw.mpi.barrier()
x, y = hex_points(1.0, 0.5, 0.025, jitter=0.5)


def initial(x, y):
    return 0.05 * x + 0.003 * np.sin(23 * x) * np.cos(13 * y)


def model(height, order):
    sp = make_surface(x, y, x < 1e-9, height, downhill_neighbours=2, neighbour_rule="slope")
    X, Y = sp.mesh.X
    ed = ErosionDepositionPrecipitation(sp, precipitation=1.0 + 0.5 * Y, m=0.5, n=1.0, d=0.0, erodibility=0.05,
                                        G=0.5, uplift=U * sp.mask.sym[0])
    hill = HillslopeDiffusion(sp, diffusivity=1.0e-5, order=order)
    hill.solver.tolerance = 1.0e-12
    return sp, ed, hill


def advance(sp, ed, hill, steps):
    for _ in range(steps):
        ed.solve(timestep=DT)
        hill.solve(timestep=DT)


results = {}
for order in (1, 2):
    sp, ed, hill = model(initial, order)
    advance(sp, ed, hill, N + 1)
    c, straight_1 = gather(sp, sp.topography)
    advance(sp, ed, hill, M - 1)
    c, straight = gather(sp, sp.topography)

    sp, ed, hill = model(initial, order)
    advance(sp, ed, hill, N)
    name = f"n5_order{order}"
    sp.mesh.write_timestep(name, index=N, outputPath=OUT, meshVars=[sp.topography])

    # restart: a new surface on the same points, flat until the file is read
    sp2, ed2, hill2 = model(lambda x, y: 0.0 * x, order)
    sp2.topography.read_timestep(name, sp.topography.clean_name, N, outputPath=OUT)
    sp2.set_topography(np.asarray(sp2.topography.array[:, 0, 0]).copy())   # rebuilds the flow network
    advance(sp2, ed2, hill2, 1)
    c2, restarted_1 = gather(sp2, sp2.topography)
    advance(sp2, ed2, hill2, M - 1)
    c2, restarted = gather(sp2, sp2.topography)
    assert np.allclose(c, c2)
    relief = straight.max() - straight.min()
    results[order] = dict(c=c, straight=straight, restarted=restarted,
                          first=float(np.max(np.abs(restarted_1 - straight_1)) / relief),
                          diff=float(np.max(np.abs(restarted - straight)) / relief))

print_table(("hillslope scheme", "after the first step", f"after {M} steps"),
            [(f"order={o}", f"{results[o]['first']:.1e}", f"{results[o]['diff']:.1e}") for o in (1, 2)])
uw.pprint("(max |h_restart - h_straight| / relief)")
ok = check("restart, order=1", results[1]["diff"], 1.0e-8)
uw.pprint(f"  [info] restart, order=2 (history not written): {results[2]['diff']:.1e}")

# %% [markdown]
# ## Figure

# %%
if uw.mpi.rank == 0:
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    r = results[1]
    c = r["c"]
    im = axes[0].tripcolor(c[:, 0], c[:, 1], r["straight"], shading="gouraud", cmap="terrain")
    axes[0].set_title(f"h after {N + M} steps straight (order=1)")
    fig.colorbar(im, ax=axes[0], fraction=0.03)
    for ax, order in zip(axes[1:], (1, 2)):
        r = results[order]
        d = (r["restarted"] - r["straight"]) / (r["straight"].max() - r["straight"].min())
        lim = np.abs(d).max() + 1e-30
        im = ax.tripcolor(c[:, 0], c[:, 1], d, shading="gouraud", cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_title(f"(restart - straight) / relief, order={order}")
        fig.colorbar(im, ax=ax, fraction=0.03, format="%.0e")
    for ax in axes:
        ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir(), "N5_restart.png"), dpi=130, bbox_inches="tight")

uw.pprint("N5:", "PASS" if ok else "FAIL")
