# %% [markdown]
# # Benchmark 5: which slope, which receivers?
#
# quagmire3 has two independent choices that enter every stream-power model.
#
# | choice | original Quagmire | alternative (now the quagmire3 default) |
# |---|---|---|
# | receivers of each node | `neighbour_rule="height"`: the lowest neighbours | `neighbour_rule="slope"`: the steepest (drop / distance) |
# | slope $S$ in $E = K Q^m S^n$ | `slope="nodal"`: `sp.slope`, the P1 gradient averaged at the node | `slope="downstream"`: `sp.downstream_slope()`, the drop to the receivers / distance |
#
# This benchmark compares the four combinations. Each test has an exact answer.
#
# - **5a. The slope itself.** On a plane, a cone and a paraboloid, $|\nabla h|$ is known.
#   The nodal slope is a consistent gradient estimate. The downstream slope is a
#   *directional* difference along one mesh edge, $|\nabla h|\cos\varphi$, with
#   $\varphi$ the angle between the edge and the gradient. So it is biased low by
#   a mesh-dependent factor that does not vanish under refinement.
# - **5b. Stability of explicit stream power.** The kinematic wave of B4c,
#   $\partial_t h = U - K|\nabla h|$, $h = U\min(t, x/K)$, on jittered meshes. The time
#   step is set by the Courant number $C = K\Delta t/\Delta x$. Upwind schemes are stable
#   for $C \lesssim 1$, and a centred slope is not stable at any $C$.
# - **5c. The steady state.** Uplift against $E = K A^{1/2} S$ until
#   $\partial_t h = 0$ (B4d). The slope–area law $S = (U/K)A^{-1/2}$ should hold for the
#   *true* gradient of the steady surface. With the downstream slope it holds
#   exactly for the slope the model uses. How close the true gradient
#   $|\nabla h|$ comes to it depends on the receivers.

# %%
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import underworld3 as uw
from benchmark_utils import (hex_points, disc_points, make_surface, gather, order_of_convergence,
                             print_table, fig_dir)     # also puts quagmire3 on the path
from quagmire3 import ErosionDepositionPrecipitation
from mpi4py import MPI

out = fig_dir()
figs = {}
ESTIMATORS = (("nodal", None, None, None), ("downstream", "height", 1, "steepest"),
              ("downstream", "slope", 1, "steepest"), ("downstream", "slope", 3, "steepest"),
              ("downstream", "slope", 3, "weighted"))


def label(slope, rule, N, kind=None):
    if slope == "nodal":
        return "nodal (sp.slope)"
    return f"downstream, {rule} rule, N = {N}" + (", weighted" if kind == "weighted" else "")


# %% [markdown]
# ## 5a. Slope estimates against $|\nabla h|$
#
# Jittered meshes; nodes within two cells of the boundary or the cone apex are
# left out. Measures:
#
# - the mean relative bias, $\langle S/|\nabla h|\rangle - 1$;
# - the RMS relative error.

# %%
SURFACES = {
    "plane": dict(points=lambda dx: hex_points(1.0, 1.0, dx, jitter=0.5), drain=lambda x, y: x < 1e-9,
                  h=lambda x, y: 0.1 * x, grad=lambda x, y: np.full_like(x, 0.1),
                  inner=lambda x, y, dx: (x > 2 * dx) & (x < 1 - 2 * dx) & (y > 2 * dx) & (y < 1 - 2 * dx)),
    "cone": dict(points=lambda dx: disc_points(1.0, dx, jitter=0.5), drain=lambda x, y: np.hypot(x, y) > 1 - 1e-9,
                 h=lambda x, y: 1.0 - np.hypot(x, y), grad=lambda x, y: np.ones_like(x),
                 inner=lambda x, y, dx: (np.hypot(x, y) > 0.1) & (np.hypot(x, y) < 1 - 2 * dx)),
    "paraboloid": dict(points=lambda dx: tuple(v - 1.0 for v in hex_points(2.0, 2.0, dx, jitter=0.5)),
                       drain=lambda x, y: (np.abs(x) > 1 - 1e-9) | (np.abs(y) > 1 - 1e-9),
                       h=lambda x, y: 2.0 - x**2 - y**2, grad=lambda x, y: 2.0 * np.hypot(x, y),
                       inner=lambda x, y, dx: (np.hypot(x, y) > 0.1) & (np.abs(x) < 0.8) & (np.abs(y) < 0.8)),
}
sizes = (0.04, 0.02, 0.01)
slope_rows, slope_err = [], {}
for name, s in SURFACES.items():
    for dx in sizes:
        x, y = s["points"](dx)
        for slope, rule, N, kind in ESTIMATORS:
            sp = make_surface(x, y, s["drain"](x, y), s["h"], downhill_neighbours=N or 1,
                              neighbour_rule=rule or "slope")
            S = sp._graph_values(sp.slope) if slope == "nodal" else sp.downstream_slope(kind)
            c, S = gather(sp, S)
            keep = s["inner"](c[:, 0], c[:, 1], dx)
            ratio = S[keep] / s["grad"](c[keep, 0], c[keep, 1])
            bias, rms = float(np.mean(ratio) - 1.0), float(np.sqrt(np.mean((ratio - 1.0) ** 2)))
            slope_err.setdefault((name, slope, rule, N, kind), []).append((bias, rms))
            if name == "paraboloid" and dx == 0.02:
                figs[("ratio", slope, rule, N, kind)] = ratio
for (name, slope, rule, N, kind), e in slope_err.items():
    e = np.array(e)
    slope_rows.append((name, label(slope, rule, N, kind), *(f"{b:+.3f}" for b in e[:, 0]), *(f"{r:.3f}" for r in e[:, 1]),
                       f"{order_of_convergence(sizes, e[:, 1]):.2f}"))
print_table(("surface", "slope", *(f"bias dx={d}" for d in sizes), *(f"RMS dx={d}" for d in sizes), "RMS order"),
            slope_rows)

# %% [markdown]
# **Nodal slope.** Unbiased; it converges at first order. On the plane it is exact,
# since the P1 gradient of a linear field is exact.
#
# **Downstream slope.** Biased low, and the bias does not shrink with $\Delta x$: it
# is $\langle\cos\varphi\rangle - 1$, set by the angles of the mesh edges.
#
# - **Steepest-neighbour rule:** a few percent (2–4 %).
# - **Lowest-neighbour rule:** the receiver is often a long, oblique edge, so the
#   bias is up to 10 % (cone).
# - **Number of receivers:** with the default `kind="steepest"`, $S$ is the slope to
#   the steepest receiver, so the bias does not depend on $N$.
# - **`kind="weighted"`:** the routing-weighted mean over three receivers, as in the
#   first version of `downstream_slope`. It averages in gentler directions and is
#   20–29 % low. That is why the steepest receiver became the default.
#
# As a *measurement* of $|\nabla h|$, the nodal slope is the better estimate. The
# downstream slope earns its place through stability (5b) and through being the
# bed slope the flow sees (5c).

# %% [markdown]
# ## 5b. Stability: the kinematic wave at different Courant numbers
#
# $\partial_t h = U - K S$ ($m = 0$, $n = 1$), $U = 10^{-3}$, $K = 0.5$, from $h = 0$ to
# $t = 1$, with base level at $x = 0$. Jittered mesh, one receiver. The time step is
# $\Delta t = C\,\Delta x / K$. A run is *unstable* when $h$ leaves $[-Ut, 10\,Ut]$.
# Otherwise the table gives the mean error against $U\min(t, x/K)$ as a multiple of $Ut$.

# %%
U, K = 1.0e-3, 0.5


def is_unstable(sp, bound):
    h = sp._graph_values(sp.topography)[sp._owned]
    bad = bool(np.any(~np.isfinite(h)) or np.any(np.abs(h) > bound))
    return uw.mpi.comm.allreduce(bad, op=MPI.LOR) if uw.mpi.size > 1 else bad


def wave(dx, C, slope, rule, t_end=1.0):
    x, y = hex_points(1.0, 0.5, dx, jitter=0.5)
    sp = make_surface(x, y, x < 1e-9, lambda x, y: 0.0 * x, downhill_neighbours=1, neighbour_rule=rule)
    ed = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=0.0, n=1.0, d=0.0, erodibility=K,
                                        uplift=U * sp.mask.sym[0], slope=slope)
    n = int(np.ceil(t_end / (C * dx / K)))
    for step in range(n):
        ed.solve(timestep=t_end / n)
        if is_unstable(sp, 10.0 * U * t_end):
            return None, step + 1
    c, h = gather(sp, sp.topography)
    return float(np.mean(np.abs(h - U * np.minimum(t_end, c[:, 0] / K))) / U), n


courants = (0.1, 0.2, 0.4, 0.8, 1.0, 1.5)
COMBOS = (("nodal", "height"), ("nodal", "slope"), ("downstream", "height"), ("downstream", "slope"))
stab_rows, stab = [], {}
for slope, rule in COMBOS:
    row = []
    for C in courants:
        err, steps = wave(0.02, C, slope, rule)
        stab[(slope, rule, C)] = err
        row.append(f"unstable @{steps}" if err is None else f"{err:.2e}")
    stab_rows.append((f"{slope} / {rule}", *row))
print_table(("slope / receivers (dx = 0.02)", *(f"C = {C}" for C in courants)), stab_rows)

refine_rows = []
for slope, rule in COMBOS:
    row = []
    for dx in sizes:
        err, steps = wave(dx, 0.4, slope, rule)
        row.append(f"unstable @{steps}" if err is None else f"{err:.2e}")
    refine_rows.append((f"{slope} / {rule}", *row))
print_table(("slope / receivers (C = 0.4)", *(f"dx = {d}" for d in sizes)), refine_rows)

# %% [markdown]
# **Downstream slope.** Stable up to $C = 1$ with either rule, as expected of an
# upwind scheme. It fails beyond, where the wave crosses more than one cell per step.
#
# **Nodal slope.** A centred difference across the steep front (the base-level
# wave). With the mid-point (RK2) step it amplifies the shortest waves. It
# survives only while the run is short compared with the growth time, so it fails
# once the mesh is refined or the step is large. `estimate_dt()` does not
# protect it.
#
# This is the main reason for the default `slope="downstream"`.

# %% [markdown]
# ## 5c. Steady state: model slope, bed slope and the valley walls
#
# B4d with all four combinations: uplift against $E = K A^{1/2}S$ ($K = 0.05$), jittered
# mesh dx = 0.04, until $\max|\partial_t h| < 10^{-4}U$. At steady state the slope that
# drives erosion must obey the slope–area law $S = (U/K)A^{-1/2}$ (Whipple & Tucker
# 1999).
#
# - **Model slope.** With the downstream slope this is exact for the slope the
#   model uses, whatever the receivers. The check is $\max|K A^{1/2} S/U - 1|$.
# - **Nodal slope of the steady surface.** For comparison, the table also reports
#   $|\nabla h|_{\rm nodal}/(U/K)A^{-1/2}$, separately for channel nodes ($A$ > 10 cells)
#   and hillslope nodes.
# - **Relief.** The total relief, and the fraction of nodes that are channels.

# %%
def steady_state(slope, rule, dx=0.04, K=0.05, max_steps=20000, tolerance=1.0e-4):
    x, y = hex_points(1.0, 0.5, dx, jitter=0.5)
    sp = make_surface(x, y, x < 1e-9, lambda x, y: 0.0 * x, downhill_neighbours=1, neighbour_rule=rule)
    ed = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=0.5, n=1.0, d=0.0, erodibility=K,
                                        uplift=U * sp.mask.sym[0], slope=slope)
    t = 0.0
    for step in range(1, max_steps + 1):
        h0 = sp._graph_values(sp.topography)[sp._owned].copy()
        dt = 0.5 * ed.estimate_dt()
        ed.solve(timestep=dt)
        t += dt
        if is_unstable(sp, 10.0 * U / K):
            return {"unstable": True, "t": t, "steps": step}
        rate = np.max(np.abs(sp._graph_values(sp.topography)[sp._owned] - h0), initial=0.0) / dt / U
        if uw.mpi.size > 1:
            rate = uw.mpi.comm.allreduce(rate, op=MPI.MAX)
        if rate < tolerance:
            break
    ed.update_rates()
    c, A, S_model, S_true, mask, h = gather(sp, ed.discharge, ed.slope_values(), sp.slope, sp.mask, sp.topography)
    interior = mask > 0.5
    law = (U / K) * A[interior] ** -0.5
    cell = 0.5 * np.sqrt(3.0) * dx**2
    return {"unstable": False, "t": t, "steps": step, "A": A[interior], "model": S_model[interior] / law,
            "true": S_true[interior] / law, "channel": A[interior] > 10 * cell, "relief": float(h.max())}


steady_rows, steady = [], {}
for slope, rule in COMBOS:
    r = steady_state(slope, rule)
    steady[(slope, rule)] = r
    if r["unstable"]:
        steady_rows.append((f"{slope} / {rule}", r["steps"], "unstable", "", "", "", ""))
        continue
    ch = r["channel"]
    q = lambda v: f"{np.median(v):.3f} [{np.percentile(v, 25):.2f}-{np.percentile(v, 75):.2f}]"
    steady_rows.append((f"{slope} / {rule}", r["steps"], f"{np.max(np.abs(r['model'] - 1)):.1e}",
                        q(r["true"][ch]), q(r["true"][~ch]), f"{r['relief']:.4f}", f"{ch.mean():.2f}"))
print_table(("slope / receivers", "steps", "max |model law - 1|", "nodal/law channels: median [IQR]",
             "nodal/law hillslopes: median [IQR]", "relief", "channel fraction"), steady_rows)

# %% [markdown]
# **Nodal slope.** Never reaches the steady state: it is unstable, as in 5b.
#
# **Downstream slope.** The slope–area law holds to the stopping tolerance with
# either rule. The nodal slope of the same steady surface is about **twice** the
# law in the channels. A channel node sits at the bottom of a V-shaped valley, and
# the P1 gradient averaged over its cells is dominated by the valley walls, not by
# the bed. So `sp.slope` is not the bed slope of a channel, and a stream-power law
# written with it would erode the channels by the steepness of their banks.
#
# The downstream slope is the bed slope, the "downhill bed slope" of the stream
# power law (Moresi, Mather & Beucher 2018).
#
# **The two rules.**
#
# - Both reach the same law.
# - The lowest-neighbour rule needs more steps and builds about 12 % more relief,
#   because its zig-zag flow paths are longer.

# %% [markdown]
# ## Figures

# %%
if uw.mpi.rank == 0:
    colours = {"nodal": "#1b9e77", ("downstream", "height"): "#d95f02", ("downstream", "slope"): "#7570b3"}
    fig, axes = plt.subplots(2, 2, figsize=(15, 11.5))
    axes = axes.ravel()
    fig.subplots_adjust(hspace=0.3, wspace=0.35)
    # (a) distribution of S / |grad h| on the paraboloid
    ax = axes[0]
    bins = np.linspace(0.4, 1.3, 91)
    for slope, rule, N, kind in ESTIMATORS:
        ax.hist(figs[("ratio", slope, rule, N, kind)], bins=bins, histtype="step", lw=1.5, density=True,
                label=label(slope, rule, N, kind))
    ax.axvline(1.0, color="k", lw=0.8)
    ax.set_xlabel("S / |∇h|  (paraboloid, jittered, dx = 0.02)")
    ax.set_ylabel("density")
    ax.set_title("5a. Slope estimates")
    ax.legend(fontsize=7)
    # (b) bias and RMS against dx
    ax = axes[1]
    for (slope, rule, N, kind), style in zip(ESTIMATORS, ("o-", "s--", "^-", "v-", "x:")):
        e = np.array(slope_err[("paraboloid", slope, rule, N, kind)])
        ax.loglog(sizes, e[:, 1], style, label=label(slope, rule, N, kind))
    ax.set_xlabel("mesh size dx")
    ax.set_ylabel("RMS relative error of S (paraboloid)")
    ax.set_title("5a. Convergence: only the nodal slope converges")
    ax.legend(fontsize=7)
    # (c) stability map
    ax = axes[2]
    for k, (slope, rule) in enumerate(COMBOS):
        for j, C in enumerate(courants):
            err = stab[(slope, rule, C)]
            ax.scatter(j, k, s=1500, marker="s", c="#d73027" if err is None else "#1a9850")
            ax.text(j, k, "unstable" if err is None else f"{err:.1e}", ha="center", va="center", fontsize=6.5,
                    color="w")
    ax.set_xticks(range(len(courants)), [str(c) for c in courants])
    ax.set_yticks(range(len(COMBOS)), [f"{s} / {r}" for s, r in COMBOS])
    ax.set_xlabel("Courant number C = K dt / dx")
    ax.set_xlim(-0.6, len(courants) - 0.4)
    ax.set_ylim(-0.6, len(COMBOS) - 0.4)
    ax.set_title("5b. Kinematic wave, dx = 0.02:\nstable (green, mean error / Ut) or unstable (red)")
    # (d) steady state: true gradient / law
    ax = axes[3]
    for (slope, rule), r in steady.items():
        if r["unstable"]:
            continue
        ax.loglog(r["A"], r["true"], ".", ms=3, alpha=0.6, color=colours[(slope, rule)],
                  label=f"nodal |∇h| / law, {slope} / {rule}")
        ax.loglog(r["A"], r["model"], "x", ms=3, color="k", alpha=0.4)
    ax.axhline(1.0, color="k", lw=1, label="the law (black x: the model's downstream slope)")
    ax.set_xlabel("upstream area A")
    ax.set_ylabel("slope / (U/K) A^-1/2")
    ax.set_title("5c. Steady state: the model slope obeys the law,\nthe nodal slope (valley walls) does not")
    ax.legend(fontsize=7)
    fig.savefig(f"{out}/B5_slope_choices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
