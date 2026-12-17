# %% [markdown]
# # NM3: hillslope diffusion with uplift — quagmire3, fastscapelib and the analytic solution
#
# A square block $[0, L]^2$ is uplifted at a uniform $U$ and smoothed by linear
# hillslope diffusion, with all edges at base level $h = 0$:
#
# $$\partial_t h = U + \kappa\nabla^2 h, \qquad h(x, y, 0) = 0 .$$
#
# The solution is a double sine series ($p, q$ odd):
#
# $$h = \sum_{p,q}\frac{16\,U}{\pi^2 p q\,\kappa\lambda_{pq}}\left(1 - e^{-\kappa\lambda_{pq} t}\right)
# \sin\frac{p\pi x}{L}\sin\frac{q\pi y}{L}, \qquad \lambda_{pq} = \frac{\pi^2(p^2 + q^2)}{L^2}.$$
#
# It rises to the steady dome $\kappa\nabla^2 h = -U$, with time scale
# $\tau = L^2/(2\pi^2\kappa)$.
#
# **The two codes** use the same splitting: uplift for $\Delta t$, then one implicit
# diffusion step.
#
# - **fastscapelib:** `DiffusionADIEroder` on a raster (alternating-direction
#   implicit finite differences, as in FastScape).
# - **quagmire3:** `uw.systems.Diffusion` (P1 finite elements, backward Euler) through
#   `sp.diffuse`, on the triangulated raster points.
#
# Errors are measured at $t = \tau/2$ and $t = 3\tau$ (close to steady), relative to
# the steady maximum.

# %%
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import underworld3 as uw
from nm_utils import fs, raster_points, quagmire3_on_points, Timer, print_table, FIG_DIR, order_of_convergence

L, U, KAPPA = 10.0e3, 1.0e-4, 10.0
TAU = L**2 / (2 * np.pi**2 * KAPPA)
DT = TAU / 100.0
TIMES = (0.5 * TAU, 3.0 * TAU)


def analytic(x, y, t, terms=79):
    h = np.zeros_like(x)
    for p in range(1, terms + 1, 2):
        for q in range(1, terms + 1, 2):
            lam = np.pi**2 * (p**2 + q**2) / L**2
            h += (16 * U / (np.pi**2 * p * q * KAPPA * lam) * (1 - np.exp(-KAPPA * lam * t))
                  * np.sin(p * np.pi * x / L) * np.sin(q * np.pi * y / L))
    return h


h_steady_max = analytic(np.array([L / 2]), np.array([L / 2]), 1e3 * TAU)[0]


def run_fastscape(nx):
    dx = L / (nx - 1)
    grid = fs.RasterGrid([nx, nx], [dx, dx], fs.NodeStatus.FIXED_VALUE)
    diff = fs.DiffusionADIEroder(grid, KAPPA)
    x, y = raster_points(nx, nx, dx)
    interior = ((x > 0) & (y > 0) & (x < L - 1e-6) & (y < L - 1e-6)).reshape(nx, nx)
    h = np.zeros((nx, nx))
    out, t, timer = {}, 0.0, Timer()
    with timer:
        for target in TIMES:
            while t < target - 1e-6:
                h = h + np.where(interior, U * DT, 0.0)
                h = h - diff.erode(h, DT)
                t += DT
            out[target] = h.ravel().copy()
    return x, y, out, timer.total


def run_quagmire3(nx):
    dx = L / (nx - 1)
    x, y = raster_points(nx, nx, dx)
    edge = (x < 1e-6) | (y < 1e-6) | (x > L - 1e-6) | (y > L - 1e-6)
    sp, order = quagmire3_on_points(x, y, edge, lambda xx, yy: np.zeros_like(xx), downhill_neighbours=1)
    hill = uw.systems.Diffusion(sp.mesh, sp.topography, order=1)
    hill.constitutive_model = uw.constitutive_models.DiffusionModel
    hill.constitutive_model.Parameters.diffusivity = KAPPA
    hill.add_dirichlet_bc(0.0, "All_Boundaries")
    hill.tolerance = 1e-10
    interior = np.asarray(sp.bmask)
    out, t, timer = {}, 0.0, Timer()
    with timer:
        for target in TIMES:
            while t < target - 1e-6:
                h = sp._graph_values(sp.topography)
                sp._set_height(h + np.where(interior, U * DT, 0.0))
                sp.diffuse(hill, DT)
                t += DT
            out[target] = sp._graph_values(sp.topography)[order]
    return x, y, out, timer.total


# %%
rows, conv, profiles = [], {}, {}
sizes = (26, 51, 101)
for nx in sizes:
    for label, runner in (("fastscapelib ADI", run_fastscape), ("quagmire3 FE", run_quagmire3)):
        x, y, out, wall = runner(nx)
        errs = []
        for t in TIMES:
            exact = analytic(x, y, t)
            errs.append(float(np.max(np.abs(out[t] - exact)) / h_steady_max))
        conv.setdefault(label, []).append(errs)
        rows.append((label, nx, f"{L / (nx - 1):.0f}", f"{errs[0]:.2e}", f"{errs[1]:.2e}", f"{wall:.2f}"))
        if nx == 51:
            mid = np.abs(y - L / 2) < 1e-6
            profiles[label] = (x[mid], {t: out[t][mid] for t in TIMES})
print_table(("code", "nodes per side", "dx (m)", "max err / h_max, t = tau/2", "max err / h_max, t = 3 tau",
             "wall (s)"), rows)
for label, e in conv.items():
    e = np.array(e)
    print(f"{label}: order in dx  t = tau/2: {order_of_convergence([L / (n - 1) for n in sizes], e[:, 0]):.2f}, "
          f"t = 3 tau: {order_of_convergence([L / (n - 1) for n in sizes], e[:, 1]):.2f}")

# %% [markdown]
# **Both codes match the analytic solution** to within 0.5 % of the steady maximum.
#
# **fastscapelib.** Its error, about 3.4e-3, does not change with dx: it is the time
# error of the split uplift + ADI step. It falls to 1.0e-3 with Δt = τ/400 and to
# 3.8e-4 with Δt = τ/1600 (checked separately).
#
# **quagmire3.** Its finite-element solution converges in space at about first order
# here, to 1.2e-3 at 100 m. With the same Δt, the P1 backward-Euler step is more
# accurate in time than the split ADI step.
#
# **Cost.** fastscapelib's ADI is a tridiagonal sweep in C++ (0.15 s for 300 steps
# on 10k nodes). quagmire3 takes 126 s (160 s before the faster rebuild of 2026-11-29):
# each step does a PETSc FE solve, which is now most of the cost, plus a rebuild of
# the flow network after the uplift. This test does not need the network, but quagmire3
# always rebuilds it when the topography changes.

# %% [markdown]
# ## Figure

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
ax = axes[0]
xx = np.linspace(0, L, 400)
for t, style in zip(TIMES, ("-", "--")):
    ax.plot(xx / 1e3, analytic(xx, np.full_like(xx, L / 2), t), "k" + style, lw=1.5,
            label=f"analytic, t = {t / TAU:.1f} tau")
    for (label, (px, pt)), marker in zip(profiles.items(), ("o", "s")):
        o = np.argsort(px)
        ax.plot(px[o] / 1e3, pt[t][o], marker, ms=3, label=f"{label}, t = {t / TAU:.1f} tau")
ax.set_xlabel("x (km), section y = L/2")
ax.set_ylabel("h (m)")
ax.set_title("NM3. Uplift + linear diffusion (51 × 51 nodes)")
ax.legend(fontsize=7)
ax = axes[1]
for (label, e), marker in zip(conv.items(), ("o", "s")):
    e = np.array(e)
    ax.loglog([L / (n - 1) for n in sizes], e[:, 0], marker + "-", label=f"{label}, t = tau/2")
    ax.loglog([L / (n - 1) for n in sizes], e[:, 1], marker + "--", label=f"{label}, t = 3 tau")
ax.set_xlabel("dx (m)")
ax.set_ylabel("max error / steady max height")
ax.set_title("NM3. Error against the analytic series")
ax.legend(fontsize=7)
fig.savefig(f"{FIG_DIR}/NM3_diffusion_uplift.png", dpi=140, bbox_inches="tight")
plt.close(fig)
