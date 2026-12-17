# %% [markdown]
# # Benchmark 4: surface processes against analytic solutions
#
# | Test | Process | Analytic solution |
# |---|---|---|
# | 4a | nodal slope `sp.slope` | paraboloid $h = x^2 + y^2$: $\lvert\nabla h\rvert = 2r$ |
# | 4b | hillslope diffusion (`uw.systems.Diffusion` + `sp.diffuse`), backward Euler and BDF2 | $h = e^{-2\pi^2\kappa t}\sin\pi x \sin\pi y$, $h = 0$ on the edges |
# | 4c | uplift against stream power, $m = 0$, $n = 1$ | $\partial_t h = U - K\lvert\nabla h\rvert$ from $h = 0$, base level at $x = 0$: $h = U\min(t, x/K)$ (a kinematic wave moving upstream at speed $K$) |
# | 4d | steady state of uplift and stream power, $m = 1/2$, $n = 1$ | slope–area law $S = (U/K)A^{-m}$ at every node, whatever the channel network |
# | 4e | deposition of Yuan et al. (2019) / goSPL ($G$) | uniform erosion $E$: $Q_s = E\,Q/(1 + G)$, so $D = G\,Q_s/Q = \frac{G}{1+G}E$ exactly, node by node |
#
# 4a–4b check the discrete operators (convergence with the mesh size and the
# time step). 4c–4d check the explicit stream-power update of
# `ErosionDepositionPrecipitation` (mid-point steps of $U - E + D$), with the
# nodal slope (`slope="nodal"`, Quagmire) and the upwind slope along the flow
# network (`slope="downstream"`, added to quagmire3 with this benchmark). 4e checks the
# deposition recursion, which reproduces the analytic ratio for any mesh and
# routing (the recursion is exact for uniform $E$; see the derivation below).

# %%
import numpy as np
import sympy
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

# %% [markdown]
# ## 4a. Nodal slope on a paraboloid

# %%
sizes = (0.08, 0.04, 0.02, 0.01)
slope_err = []
for dx in sizes:
    x, y = hex_points(2.0, 2.0, dx, jitter=0.5)
    sp = make_surface(x - 1.0, y - 1.0, np.zeros(x.size, bool) | (np.abs(x - 1) > 1 - 1e-9) | (np.abs(y - 1) > 1 - 1e-9),
                      lambda x, y: x**2 + y**2)
    c, S = gather(sp, sp.slope)
    r = np.hypot(c[:, 0], c[:, 1])
    inner = (np.abs(c[:, 0]) < 0.8) & (np.abs(c[:, 1]) < 0.8)
    slope_err.append(float(np.sqrt(np.mean((S[inner] - 2 * r[inner]) ** 2))))
    if dx == 0.04:
        figs["slope"] = (r[inner], S[inner])
print_table(("dx", *(str(d) for d in sizes), "order"),
            [("RMS error of |∇h|", *(f"{e:.2e}" for e in slope_err), f"{order_of_convergence(sizes, slope_err):.2f}")])

# %% [markdown]
# ## 4b. Hillslope diffusion of a sine mode
#
# $\kappa = 0.01$, run to $t = 1/(2\pi^2\kappa)$ (one e-folding). Error against the
# time step on a fine mesh, and against the mesh size with a small time step.
#
# `uw.systems.Diffusion(order=1)` is backward Euler (first order, whatever
# `theta` is); `order=2` is BDF2 (second order). `sp.diffuse` has to tell the
# solver that the topography may have changed since its last solve (erosion,
# uplift, the coupler). Re-initialising the solver's history for that would set
# all its stored levels to the current field, which reduces BDF2 to a stalled
# scheme that does not converge at all ("history reset" below; the earlier
# behaviour of `sp.diffuse`). `sp.diffuse` now adds the external change to every
# stored level instead, which keeps the order.

# %%
kappa = 0.01
t_end = 1.0 / (2.0 * np.pi**2 * kappa)


def diffusion_error(dx, nsteps, order=1, reset=False):
    x, y = hex_points(1.0, 1.0, dx)
    edge = (x < 1e-9) | (x > 1 - 1e-9) | (y < 1e-9) | (y > 1 - 1e-9)
    sp = make_surface(x, y, edge, lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y))
    hill = uw.systems.Diffusion(sp.mesh, sp.topography, order=order)
    hill.constitutive_model = uw.constitutive_models.DiffusionModel
    hill.constitutive_model.Parameters.diffusivity = kappa
    hill.add_dirichlet_bc(0.0, "All_Boundaries")
    hill.tolerance = 1.0e-10
    dt = t_end / nsteps
    for _ in range(nsteps):
        if reset:                 # the earlier sp.diffuse: all history levels <- current field
            hill.DuDt.initialise_history()
        sp.diffuse(hill, dt)
    c, h = gather(sp, sp.topography)
    exact = np.exp(-2.0 * np.pi**2 * kappa * t_end) * np.sin(np.pi * c[:, 0]) * np.sin(np.pi * c[:, 1])
    return float(np.max(np.abs(h - exact)))


steps = (2, 4, 8, 16)
schemes = {"backward Euler (order=1)": dict(order=1), "BDF2 (order=2)": dict(order=2),
           "BDF2, history reset": dict(order=2, reset=True)}
err_dt = {name: [diffusion_error(0.02, n, **kw) for n in steps] for name, kw in schemes.items()}
mesh_sizes = (0.1, 0.05, 0.025)
err_dx = [diffusion_error(dx, 64, order=2) for dx in mesh_sizes]
print_table(("scheme (dx = 0.02)", *(f"{n} steps" for n in steps), "order in dt"),
            [(name, *(f"{v:.2e}" for v in e), f"{order_of_convergence([t_end / n for n in steps], e):.2f}")
             for name, e in err_dt.items()])
print_table(("BDF2, 64 steps", *(f"dx={d}" for d in mesh_sizes), "order in dx"),
            [("max error", *(f"{e:.2e}" for e in err_dx), f"{order_of_convergence(mesh_sizes, err_dx):.2f}")])
figs["diffusion"] = (steps, err_dt, mesh_sizes, err_dx)

# %% [markdown]
# ## 4c. Uplift against stream power ($m = 0$, $n = 1$): a kinematic wave
#
# $\partial_t h = U - K\lvert\nabla h\rvert$ on $[0, 1] \times [0, 0.5]$, with the base level
# $h = 0$ along $x = 0$ (the outlets) and $h = 0$ at $t = 0$. The base level
# propagates upstream at speed $K$: behind the front $x < Kt$ the slope is $U/K$
# and erosion balances uplift; ahead of it the surface just rises.
#
# Time step $0.4\,\Delta x / K$ (Courant number 0.4). A run is marked unstable
# when the surface leaves $[-U t, 10\,U t]$.

# %%
U, K = 1.0e-3, 0.5


def unstable(sp, bound):
    h = sp._graph_values(sp.topography)[sp._owned]
    bad = bool(np.any(~np.isfinite(h)) or np.any(np.abs(h) > bound))
    return uw.mpi.comm.allreduce(bad, op=MPI.LOR) if uw.mpi.size > 1 else bad


def wave(dx, slope, t_end=1.0, courant=0.4):
    x, y = hex_points(1.0, 0.5, dx)
    sp = make_surface(x, y, x < 1e-9, lambda x, y: 0.0 * x, downhill_neighbours=1, neighbour_rule="slope")
    ed = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=0.0, n=1.0, d=0.0, erodibility=K,
                                        uplift=U * sp.mask.sym[0], slope=slope)
    n = int(np.ceil(t_end / (courant * dx / K)))
    for _ in range(n):
        ed.solve(timestep=t_end / n)
        if unstable(sp, 10.0 * U * t_end):
            return None
    c, h = gather(sp, sp.topography)
    return c, h, U * np.minimum(t_end, c[:, 0] / K)


wave_sizes = (0.04, 0.02, 0.01)
wave_rows, wave_err = [], {}
for slope in ("nodal", "downstream"):
    wave_err[slope] = []
    for dx in wave_sizes:
        r = wave(dx, slope)
        if r is None:
            wave_rows.append((slope, dx, "unstable", "unstable"))
            wave_err[slope].append(np.nan)
            continue
        c, h, exact = r
        e1 = float(np.mean(np.abs(h - exact))) / U
        wave_err[slope].append(e1)
        wave_rows.append((slope, dx, f"{e1:.2e}", f"{np.max(np.abs(h - exact)) / U:.2e}"))
        figs.setdefault(("wave", slope), []).append((dx, c, h, exact))
print_table(("slope", "dx", "mean |error| / (U t)", "max |error| / (U t)"), wave_rows)
for slope, e in wave_err.items():
    if np.all(np.isfinite(e)):
        uw.pprint(f"{slope} slope: order of convergence (mean error) {order_of_convergence(wave_sizes, e):.2f}")

# %% [markdown]
# ## 4d. Steady state of uplift and stream power: the slope–area law
#
# $E = K A^{1/2} S$ (precipitation 1, so the discharge is the upstream area $A$)
# against uniform uplift $U$, from $h = 0$, on a jittered mesh of
# $[0, 1] \times [0, 0.5]$ draining to $x = 0$. A channel network forms
# (a flat uplifting surface is unstable to channelisation), so the profile is
# not known in advance, but at steady state $\partial_t h = 0$ every node obeys the
# slope–area law (Whipple & Tucker 1999)
#
# $$S = \frac{U}{K}\,A^{-m},$$
#
# whatever the network. Run until $\max|\partial_t h| < 10^{-4}\,U$; the measure is
# $\max |K A^m S / U - 1|$ over the interior nodes, with $A$ from the routing.
# With the downstream slope this is the steady state of the discrete equations,
# so the error is set by the stopping tolerance. Runs stop as unstable when
# the surface leaves $[-10, 10] \times U/K$ (well beyond the steady relief).

# %%
def steady_state(dx, slope, K=0.05, max_steps=20000, tolerance=1.0e-4):
    x, y = hex_points(1.0, 0.5, dx, jitter=0.5)
    sp = make_surface(x, y, x < 1e-9, lambda x, y: 0.0 * x, downhill_neighbours=1, neighbour_rule="slope")
    ed = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=0.5, n=1.0, d=0.0, erodibility=K,
                                        uplift=U * sp.mask.sym[0], slope=slope)
    t = 0.0
    for step in range(1, max_steps + 1):
        h0 = sp._graph_values(sp.topography)[sp._owned].copy()
        dt = 0.5 * ed.estimate_dt()
        ed.solve(timestep=dt)
        t += dt
        if unstable(sp, 10.0 * U / K):
            return {"unstable": True, "t": t, "steps": step}
        rate = np.max(np.abs(sp._graph_values(sp.topography)[sp._owned] - h0), initial=0.0) / dt / U
        if uw.mpi.size > 1:
            rate = uw.mpi.comm.allreduce(rate, op=MPI.MAX)
        if rate < tolerance:
            break
    ed.update_rates()
    S_down = sp.downstream_slope()
    c, h, A, S, S_nodal, mask = gather(sp, sp.topography, ed.discharge, S_down, sp.slope, sp.mask)
    interior = mask > 0.5
    residual = K * A[interior] ** 0.5 * S[interior] / U - 1.0
    return {"unstable": False, "t": t, "steps": step, "rate": rate, "c": c, "h": h, "A": A[interior],
            "S": S[interior], "S_nodal": S_nodal[interior], "max": float(np.max(np.abs(residual))),
            "mean": float(np.mean(np.abs(residual)))}


steady_rows, steady = [], {}
for slope in ("nodal", "downstream"):
    for dx in (0.04, 0.03):
        r = steady_state(dx, slope)
        steady[(slope, dx)] = r
        if r["unstable"]:
            steady_rows.append((slope, dx, f"{r['t']:.0f}", r["steps"], "unstable", "", ""))
        else:
            steady_rows.append((slope, dx, f"{r['t']:.0f}", r["steps"], f"{r['rate']:.1e}", f"{r['mean']:.1e}",
                                f"{r['max']:.1e}"))
print_table(("slope", "dx", "t", "steps", "max |dh/dt| / U", "mean |K A^m S/U - 1|", "max |K A^m S/U - 1|"),
            steady_rows)

# %% [markdown]
# ## 4e. Yuan et al. (2019) deposition: $D/E = G/(1+G)$
#
# With $Q_{s,i} = (Q_{s,\rm in} + E_i A_i)/(1 + G A_i / Q_i)$ and uniform $E$, try
# $Q_s = c\,Q$ upstream: $Q_{s,\rm in} = c(Q_i - A_i)$, and
# $c\,Q_i(1 + G A_i/Q_i) = c(Q_i - A_i) + E A_i$ gives $c = E/(1 + G)$. So
# $D = G\,Q_s/Q = \frac{G}{1+G}E$ at every node, whatever the mesh and the routing.
# $E$ is uniform on a plane with $m = 0$.

# %%
dep_rows = []
for G in (0.25, 1.0, 4.0):
    for dn, rule in ((1, "slope"), (2, "height"), (3, "slope")):
        x, y = hex_points(1.0, 1.0, 0.03, jitter=0.5)
        sp = make_surface(x, y, x < 1e-9, lambda x, y: 0.1 * x, downhill_neighbours=dn, neighbour_rule=rule)
        ed = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=0.0, n=1.0, d=0.0, erodibility=1.0e-3, G=G,
                                            slope="nodal")   # exact P1 gradient: uniform E
        E, D = ed.update_rates()
        interior = np.asarray(sp.bmask)[sp._owned]
        ratio = (D / np.maximum(E, 1e-300))[sp._owned][interior]
        err = float(np.max(np.abs(ratio - G / (1 + G))))
        if uw.mpi.size > 1:
            err = uw.mpi.comm.allreduce(err, op=MPI.MAX)
        dep_rows.append((G, rule, dn, f"{G / (1 + G):.4f}", f"{err:.1e}"))
print_table(("G", "rule", "receivers", "G/(1+G)", "max |D/E - G/(1+G)|"), dep_rows)

# %% [markdown]
# ## Figures

# %%
if uw.mpi.rank == 0:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    r, S = figs["slope"]
    ax = axes[0, 0]
    ax.scatter(r, S, s=2, alpha=0.5, label="quagmire3 nodal slope (dx = 0.04, jittered)")
    rr = np.linspace(0, r.max(), 50)
    ax.plot(rr, 2 * rr, "k-", label="|∇h| = 2r")
    ax.set_xlabel("r")
    ax.set_ylabel("slope")
    ax.set_title("4a. Slope of h = x² + y²")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.loglog(sizes, slope_err, "o-", label="slope (4a), vs dx")
    steps_, err_dt_, ms, err_dx_ = figs["diffusion"]
    ax.loglog(ms, err_dx_, "s-", label="diffusion BDF2 (4b), vs dx")
    for (name, e), marker in zip(err_dt_.items(), ("^", "v", "x")):
        ax.loglog([t_end / n for n in steps_], e, marker + "--", label=f"diffusion {name}, vs dt")
    ax.set_xlabel("dx or dt")
    ax.set_ylabel("max error")
    ax.set_title("4a-b. Convergence of the operators")
    ax.legend(fontsize=7)

    ax = axes[0, 2]
    for slope, style in (("downstream", "-"), ("nodal", ":")):
        for dx, c, h, exact in figs.get(("wave", slope), []):
            sel = np.abs(c[:, 1] - 0.25) < dx
            o = np.argsort(c[sel, 0])
            ax.plot(c[sel, 0][o], h[sel][o] / U, style, lw=1, label=f"{slope}, dx = {dx}")
    xx = np.linspace(0, 1, 200)
    ax.plot(xx, np.minimum(1.0, xx / K), "k--", lw=1.5, label="U min(t, x/K)")
    ax.set_xlabel("x")
    ax.set_ylabel("h / U  (t = 1)")
    ax.set_title("4c. Uplift against stream power, m = 0")
    ax.legend(fontsize=7)

    ax = axes[1, 0]
    r = steady[("downstream", 0.04)]
    im = ax.tricontourf(r["c"][:, 0], r["c"][:, 1], r["h"], levels=30, cmap="terrain")
    ax.set_aspect("equal")
    fig.colorbar(im, ax=ax, label="h (steady state)", orientation="horizontal", fraction=0.06, pad=0.12)
    ax.set_title("4d. Steady landscape\n(downstream slope, dx = 0.04)", fontsize=10)

    ax = axes[1, 1]
    for (slope, dx), r in steady.items():
        if slope == "downstream" and not r["unstable"]:
            ax.loglog(r["A"], r["S"], ".", ms=2, label=f"downstream slope, dx = {dx}")
    r = steady[("downstream", 0.04)]
    ax.loglog(r["A"], r["S_nodal"], "x", ms=2, color="0.6", label="nodal slope of that surface")
    AA = np.logspace(np.log10(r["A"].min()), np.log10(r["A"].max()), 50)
    ax.loglog(AA, U / 0.05 * AA**-0.5, "k-", lw=1.2, label="S = (U/K) A^-1/2")
    ax.set_xlabel("upstream area A")
    ax.set_ylabel("slope S")
    ax.set_title("4d. Slope-area law at steady state")
    ax.legend(fontsize=7)

    ax = axes[1, 2]
    ax.axis("off")
    ax.table(cellText=[[str(v) for v in row[:4]] + [row[4]] for row in dep_rows],
             colLabels=["G", "rule", "receivers", "G/(1+G)", "max error"], loc="center")
    ax.set_title("4e. Deposition ratio D/E (exact to the sweep tolerance)")
    fig.savefig(f"{out}/B4_surface_processes.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
