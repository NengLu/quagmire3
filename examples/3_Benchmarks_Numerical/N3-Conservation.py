# %% [markdown]
# # N3. Conservation over many steps
#
# Short tests check the budget for one step or a handful (the sediment-budget test runs 8).
# A landscape run takes $10^3$–$10^5$ steps, so a small loss per step adds up. Two budgets:
#
# **(a) Sediment, with deposition.** Uplift $U$, precipitation-dependent stream power and
# Yuan-type deposition ($G = 1$) on a 1 × 0.5 jittered mesh, outflow along $x = 0$. Whatever is
# eroded and not redeposited leaves through the outflow nodes, so over each step
#
# $$\Delta V = \Delta t \Big(\textstyle\sum_i U_i a_i - Q_s^{\mathrm{out}}\Big),$$
#
# with $a_i$ the nodal areas and $Q_s^{\mathrm{out}}$ the sediment flux at the outflow
# (`sediment_to_outflow()`, read after the step: the mid-point step uses the rates of its
# second stage). We report the residual divided by the uplifted volume, per step and summed
# over 1000 steps.
#
# **(b) Hillslope volume.** Linear creep of a Gaussian bump on the unit square with closed
# boundaries keeps the volume exactly. The discrete solve keeps it to the linear-solver
# tolerance. We run 1000 steps at underworld3's default relative tolerance (`1e-4`) and at
# `1e-8`, which `HillslopeDiffusion` now uses by default.

# %%
import os
import sys

sys.path.insert(0, os.getcwd())
import numpy as np
import sympy
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import underworld3 as uw

from numerical_utils import hex_points, make_surface, print_table, fig_dir, volume, gsum, check
from quagmire3 import Quagmire, ErosionDepositionPrecipitation, HillslopeDiffusion

STEPS = 1000

# %% [markdown]
# ## (a) Sediment budget with deposition

# %%
U = 1.0e-3
x, y = hex_points(1.0, 0.5, 0.025, jitter=0.5)
sp = make_surface(x, y, x < 1e-9, lambda x, y: 0.05 * x + 0.002 * np.sin(17 * x) * np.cos(11 * y),
                  downhill_neighbours=2, neighbour_rule="slope")
X, Y = sp.mesh.X
ed = ErosionDepositionPrecipitation(sp, precipitation=1.0 + 0.5 * Y, m=0.5, n=1.0, d=0.42, erodibility=0.05,
                                    G=1.0, uplift=U * sp.mask.sym[0])
area = np.asarray(sp.area)[sp._owned]
uplift = np.asarray(sp._graph_values(sp.mask))[sp._owned] * U
lifted_per_time = gsum(uplift * area)

dt = 0.5 * ed.estimate_dt()
v = volume(sp)
residual, outflux, vols = [], [], [v]
for step in range(STEPS):
    ed.solve(timestep=dt)
    v_new = volume(sp)
    q_out = ed.sediment_to_outflow()
    residual.append((v_new - v - dt * (lifted_per_time - q_out)) / (dt * lifted_per_time))
    outflux.append(q_out / lifted_per_time)
    vols.append(v_new)
    v = v_new
residual = np.array(residual)
cumulative = np.cumsum(residual) / np.arange(1, STEPS + 1)
print_table(("steps", "max |residual| per step", "|sum of residuals| / steps", "Qs_out / (U A) at the end"),
            [(STEPS, f"{np.max(np.abs(residual)):.2e}", f"{abs(cumulative[-1]):.2e}", f"{outflux[-1]:.3f}")])

# %% [markdown]
# ## (b) Hillslope volume with closed boundaries

# %%
def bump(tolerance, steps=STEPS):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=0.05)
    s = Quagmire(mesh, downhill_neighbours=1)
    X, Y = mesh.X
    s.set_topography(sympy.exp(-((X - 0.5) ** 2 + (Y - 0.5) ** 2) / 0.02))
    hill = HillslopeDiffusion(s, diffusivity=1.0e-3)
    hill.solver.tolerance = tolerance
    v0 = volume(s)
    dt = 0.5 * hill.estimate_dt()
    drift = []
    for _ in range(steps):
        hill.solve(timestep=dt)
        drift.append(volume(s) / v0 - 1.0)
    return np.array(drift), hill.solver.tolerance


drift = {}
for tol in (1.0e-4, 1.0e-8):
    d, used = bump(tol)
    drift[used] = d
print_table(("solver tolerance", "|dV/V| after 1 step", f"|dV/V| after {STEPS} steps"),
            [(f"{t:.0e}", f"{abs(d[0]):.1e}", f"{abs(d[-1]):.1e}") for t, d in drift.items()])

ok = all([check("sediment budget, max per-step residual", np.max(np.abs(residual)), 1.0e-8),
          check(f"sediment budget, mean residual over {STEPS} steps", abs(cumulative[-1]), 1.0e-9),
          check(f"hillslope volume after {STEPS} steps (tolerance 1e-8)", abs(drift[1.0e-8][-1]), 1.0e-9)])

# %% [markdown]
# ## Figures

# %%
if uw.mpi.rank == 0:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].semilogy(np.abs(residual) + 1e-18, ".", ms=2, label="|residual| per step")
    axes[0].semilogy(np.abs(cumulative) + 1e-18, "-", label="|mean residual| so far")
    axes[0].set_xlabel("step")
    axes[0].set_ylabel(r"$(\Delta V - \Delta t\,(\sum U a - Q_s^{out})) / (\Delta t \sum U a)$")
    axes[0].set_title("(a) sediment budget, G = 1")
    axes[0].legend()
    ax2 = axes[0].twinx()
    ax2.plot(outflux, color="0.6", lw=1)
    ax2.set_ylabel(r"$Q_s^{out} / \sum U a$ (grey)")
    for t, d in sorted(drift.items(), reverse=True):
        axes[1].semilogy(np.abs(d) + 1e-18, label=f"solver tolerance {t:.0e}")
    axes[1].set_xlabel("step")
    axes[1].set_ylabel(r"$|V/V_0 - 1|$")
    axes[1].set_title("(b) hillslope volume, closed boundaries")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir(), "N3_conservation.png"), dpi=130, bbox_inches="tight")

uw.pprint("N3:", "PASS" if ok else "FAIL")
