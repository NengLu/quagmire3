# %% [markdown]
# # N2. Convergence of hillslope diffusion in space and time
#
# `HillslopeDiffusion` solves $\partial_t h = \nabla\cdot(\kappa\nabla h)$ with underworld3's
# implicit finite-element diffusion solver (P1 elements; BDF1 for `order=1`, the default, or BDF2 for `order=2`). With closed (no-flux)
# boundaries on the unit square, the mode
#
# $$h(x, y, t) = \cos(\pi x)\cos(2\pi y)\, e^{-5\pi^2\kappa t}$$
#
# is exact. We measure the error at $t$ with $5\pi^2\kappa t = 1$ (the mode decays by $e$):
#
# - **space:** mesh sizes $\Delta x = 0.1 \dots 0.0125$ with BDF2 and 128 steps (small enough not to
#   matter); P1 elements should converge at second order in the $L^2$ norm;
# - **time:** $4 \dots 32$ steps on the $\Delta x = 0.025$ mesh, measured against 512 steps on the same
#   mesh, for `order=1` (backward Euler, first order) and `order=2` (BDF2, second order).
#
# **Finding.** `theta` (default 0.5) does not change the result of underworld3's `Diffusion`
# solver: `theta=0.5` and `theta=1` give identical errors, first order in time. Only `order=2`
# is second order. `HillslopeDiffusion` passes both on unchanged, so its default
# (`theta=0.5, order=1`) is backward Euler, not Crank–Nicolson.
#
# The error is the root-mean-square nodal error divided by the initial amplitude.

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

from numerical_utils import print_table, order_of_convergence, fig_dir, gsum, check
from quagmire3 import Quagmire, HillslopeDiffusion

KAPPA = 1.0e-2
DECAY = 5.0 * np.pi ** 2
T_END = 1.0 / (DECAY * KAPPA)


def exact(x, y, t):
    return np.cos(np.pi * x) * np.cos(2 * np.pi * y) * np.exp(-DECAY * KAPPA * t)


def run(cell, steps, order=1):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=cell,
                                             regular=True)
    sp = Quagmire(mesh, downhill_neighbours=1)
    x, y = mesh.X
    sp.set_topography(sympy.cos(sympy.pi * x) * sympy.cos(2 * sympy.pi * y))
    hill = HillslopeDiffusion(sp, diffusivity=KAPPA, order=order)
    hill.solver.tolerance = 1.0e-12
    for _ in range(steps):
        hill.solve(timestep=T_END / steps)
    c = np.asarray(sp.topography.coords)
    h = np.asarray(sp.topography.array[:, 0, 0])
    err = h - exact(c[:, 0], c[:, 1], T_END)
    n = gsum(np.ones_like(h))
    return np.sqrt(gsum(err ** 2) / n), (c, h, err)


def run_theta(cell, steps, theta):
    """As run(), order=1, with theta passed to the solver: the error only."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=cell,
                                             regular=True)
    sp = Quagmire(mesh, downhill_neighbours=1)
    x, y = mesh.X
    sp.set_topography(sympy.cos(sympy.pi * x) * sympy.cos(2 * sympy.pi * y))
    hill = HillslopeDiffusion(sp, diffusivity=KAPPA, theta=theta)
    hill.solver.tolerance = 1.0e-12
    for _ in range(steps):
        hill.solve(timestep=T_END / steps)
    c = np.asarray(sp.topography.coords)
    err = np.asarray(sp.topography.array[:, 0, 0]) - exact(c[:, 0], c[:, 1], T_END)
    return np.sqrt(gsum(err ** 2) / gsum(np.ones_like(err)))


# %% [markdown]
# ## Space

# %%
cells = [0.1, 0.05, 0.025, 0.0125]
space = [run(c, steps=128, order=2)[0] for c in cells]
p_space = order_of_convergence(cells, space)
print_table(("dx", "RMS error"), [(c, f"{e:.3e}") for c, e in zip(cells, space)])
uw.pprint(f"order in space: {p_space:.2f}")

# %% [markdown]
# ## Time

# %%
steps = [4, 8, 16, 32]
CELL_T = 0.025
time_err = {}
for order in (1, 2):
    # the error against the same mesh with 512 steps: the time error alone, without the space error
    reference = run(CELL_T, 512, order)[1][1]
    time_err[order] = []
    for n in steps:
        h = run(CELL_T, n, order)[1][1]
        time_err[order].append(np.sqrt(gsum((h - reference) ** 2) / gsum(np.ones_like(h))))
dts = [T_END / n for n in steps]
p_be = order_of_convergence(dts, time_err[1])
p_bdf2 = order_of_convergence(dts, time_err[2])
theta_same = abs(run(0.05, 8, 1)[0] / run_theta(0.05, 8, 1.0) - 1.0)
print_table(("steps", "order=1 error", "order=2 error"),
            [(n, f"{a:.3e}", f"{b:.3e}") for n, a, b in zip(steps, time_err[1], time_err[2])])
uw.pprint(f"order in time: order=1 (BDF1) {p_be:.2f}, order=2 (BDF2) {p_bdf2:.2f}")
uw.pprint(f"theta = 0.5 vs theta = 1 (order=1, 8 steps): relative difference of the errors {theta_same:.1e}")

ok = all([check("space: shortfall of the order below 1.8", max(0.0, 1.8 - p_space), 0.0),
          check("order=1: shortfall of the order below 0.9", max(0.0, 0.9 - p_be), 0.0),
          check("order=2: shortfall of the order below 1.8", max(0.0, 1.8 - p_bdf2), 0.0)])

# %% [markdown]
# ## Figures

# %%
_, (c, h, err) = run(0.025, 128, order=2)
if uw.mpi.rank == 0:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    im = axes[0].tripcolor(c[:, 0], c[:, 1], err, shading="gouraud", cmap="RdBu_r")
    axes[0].set_aspect("equal")
    axes[0].set_title(r"error at $5\pi^2\kappa t = 1$, $\Delta x = 0.025$, BDF2")
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    axes[1].loglog(cells, space, "o-", label=f"P1, order {p_space:.2f}")
    axes[1].loglog(cells, space[0] * (np.array(cells) / cells[0]) ** 2, "k:", label="slope 2")
    axes[1].set_xlabel(r"$\Delta x$")
    axes[1].set_ylabel("RMS error")
    axes[1].set_title("space")
    axes[1].legend()
    axes[2].loglog(dts, time_err[1], "s-", label=f"order=1 (BDF1; any theta), order {p_be:.2f}")
    axes[2].loglog(dts, time_err[2], "o-", label=f"order=2 (BDF2), order {p_bdf2:.2f}")
    axes[2].set_xlabel(r"$\Delta t$")
    axes[2].set_title(r"time ($\Delta x = 0.025$, vs 512 steps)")
    axes[2].legend()
    from matplotlib.ticker import NullFormatter
    for ax in axes[1:]:
        ax.xaxis.set_minor_formatter(NullFormatter())
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir(), "N2_convergence.png"), dpi=130, bbox_inches="tight")

uw.pprint("N2:", "PASS" if ok else "FAIL")
