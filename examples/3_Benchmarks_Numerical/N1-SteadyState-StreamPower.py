# %% [markdown]
# # N1. Steady state of uplift and stream power for $n \ne 1$
#
# Every erosion test so far uses the slope exponent $n = 1$. This benchmark runs
# uniform uplift $U$ against detachment-limited stream power
#
# $$\partial_t h = U - K A^m S^n$$
#
# to steady state for $n = 2/3,\ 1,\ 3/2,\ 2$, with the concavity $m/n = 1/2$ held fixed.
# At steady state $\partial_t h = 0$, so **every interior node** obeys
#
# $$K A^m S^n = U \quad\Longleftrightarrow\quad S = \left(\frac{U}{K}\right)^{1/n} A^{-m/n},$$
#
# whatever the channel network looks like. The network is not known in advance (a flat
# uplifting block channelises), but the law is.
#
# **Set-up.** A 1 × 0.5 jittered hexagonal mesh, outflow along $x = 0$, steepest receiver
# (`neighbour_rule="slope"`, one receiver), the upwind (downstream) slope, mid-point steps of
# `ErosionDepositionPrecipitation` with $P = 1$, $d = 0$, $G = 0$. The run stops when
# $\max|\partial_t h| / U < 10^{-4}$.
#
# **Time step.** `estimate_dt()` is the time to move one slope length at the erosion rate.
# The explicit scheme is a kinematic wave with speed $n K A^m S^{n-1}$, so the step is divided by
# $n$ for $n > 1$.
#
# **Checks.**
# - $\max_i |K A_i^m S_i^n / U - 1|$ at the interior nodes is at the stopping tolerance, $10^{-4}$;
# - relief scales as $(U/K)^{1/n}$ for the same $m/n$ (the networks differ, so only roughly).

# %%
import os
import sys
import time

sys.path.insert(0, os.getcwd())
import numpy as np
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import underworld3 as uw
from mpi4py import MPI

from numerical_utils import hex_points, make_surface, gather, print_table, fig_dir, heights, gmax, check
from quagmire3 import ErosionDepositionPrecipitation

U = 1.0e-3
DX = 0.025
TOLERANCE = 1.0e-4
CASES = [(2.0 / 3.0, 0.02), (1.0, 0.05), (1.5, 0.2), (2.0, 0.5)]      # (n, K)


# %%
def steady_state(n, K, dx=DX, max_steps=40000):
    x, y = hex_points(1.0, 0.5, dx, jitter=0.5)
    sp = make_surface(x, y, x < 1e-9, lambda x, y: 1.0e-3 * x, downhill_neighbours=1, neighbour_rule="slope")
    m = 0.5 * n
    ed = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=m, n=n, d=0.0, erodibility=K,
                                        uplift=U * sp.mask.sym[0], slope="downstream")
    t, history = 0.0, []
    for step in range(1, max_steps + 1):
        h0 = heights(sp)
        dt = 0.5 * ed.estimate_dt() / max(n, 1.0)
        ed.solve(timestep=dt)
        t += dt
        h = heights(sp)
        if not np.all(np.isfinite(h)):
            raise RuntimeError(f"n = {n}: the surface blew up at step {step}")
        rate = gmax(np.abs(h - h0)) / dt / U
        history.append((t, rate, gmax(h)))
        if rate < TOLERANCE:
            break
    ed.update_rates()
    c, h, A, S, mask = gather(sp, sp.topography, ed.discharge, sp.downstream_slope(), sp.mask)
    inner = mask > 0.5
    residual = K * A[inner] ** m * S[inner] ** n / U - 1.0
    return dict(n=n, K=K, m=m, steps=step, t=t, rate=rate, c=c, h=h, A=A[inner], S=S[inner],
                residual=residual, history=np.array(history))


results = []
for n, K in CASES:
    t0 = time.time()
    results.append(steady_state(n, K))
    results[-1]["wall"] = time.time() - t0

rows = [(f"{r['n']:.2f}", r["K"], r["steps"], f"{r['t']:.0f}", f"{np.max(np.abs(r['residual'])):.1e}",
         f"{np.mean(np.abs(r['residual'])):.1e}", f"{r['h'].max():.3f}",
         f"{r['h'].max() / (U / r['K']) ** (1 / r['n']):.2f}", f"{r['wall']:.0f}")
        for r in results]
print_table(("n", "K", "steps", "t", "max |res|", "mean |res|", "relief", "relief / (U/K)^(1/n)", "wall [s]"), rows)

ok = all(check(f"slope-area law, n = {r['n']:.2f}", np.max(np.abs(r["residual"])), 2 * TOLERANCE) for r in results)

# %% [markdown]
# ## Figures
#
# Left: the steady surface for $n = 2$. Right: slope against area at every interior node, with the
# law $S = (U/K)^{1/n} A^{-m/n}$ (lines). Each $n$ falls on its own line.

# %%
if uw.mpi.rank == 0:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
    r = results[-1]
    im = axes[0].tripcolor(r["c"][:, 0], r["c"][:, 1], r["h"], shading="gouraud", cmap="terrain")
    axes[0].set_aspect("equal")
    axes[0].set_title(f"steady state, n = {r['n']:.0f}, m = {r['m']:.0f}")
    fig.colorbar(im, ax=axes[0], label="h", orientation="horizontal", fraction=0.06, pad=0.14)
    colours = plt.cm.viridis(np.linspace(0, 0.9, len(results)))
    for r, col in zip(results, colours):
        axes[1].loglog(r["A"], r["S"], ".", ms=2, color=col, alpha=0.5)
        a = np.logspace(np.log10(r["A"].min()), np.log10(r["A"].max()), 50)
        axes[1].loglog(a, (U / r["K"]) ** (1 / r["n"]) * a ** (-r["m"] / r["n"]), "-", color=col,
                       label=f"n = {r['n']:.2f}: max |res| {np.max(np.abs(r['residual'])):.0e}")
    axes[1].set_xlabel("upstream area A")
    axes[1].set_ylabel("downstream slope S")
    axes[1].set_title(r"slope–area law $K A^m S^n = U$ (lines)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir(), "N1_steady_state_n.png"), dpi=130, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(6, 3.6))
    for r, col in zip(results, colours):
        ax.semilogy(r["history"][:, 0], r["history"][:, 1], color=col, label=f"n = {r['n']:.2f}")
    ax.axhline(TOLERANCE, color="k", ls=":", lw=1)
    ax.set_xlabel("t")
    ax.set_ylabel(r"max $|\partial_t h| / U$")
    ax.set_title("approach to steady state")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir(), "N1_approach.png"), dpi=130, bbox_inches="tight")

uw.pprint("N1:", "PASS" if ok else "FAIL")
