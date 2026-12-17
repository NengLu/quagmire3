# %% [markdown]
# # NM2: uplift against stream power to steady state — quagmire3, fastscapelib and the analytic law
#
# The standard FastScape experiment (Braun & Willett 2013, Fig. 6). A square
# block, 100 km a side, is uplifted at a uniform $U$ and eroded by the stream power law
#
# $$\partial_t h = U - K A^m S^n, \qquad m = 0.4,\; n = 1,$$
#
# with all four edges held at base level. It starts from 1 m of random noise and
# runs until erosion balances uplift everywhere.
#
# **Analytic check.** At steady state every channel obeys the slope–area law
#
# $$S = k_s A^{-\theta}, \qquad k_s = (U/K)^{1/n},\; \theta = m/n .$$
#
# **Three runs, same physics:**
#
# | Run | Grid | Routing | Time stepping |
# |---|---|---|---|
# | fastscapelib, raster | 101 × 101 raster, D8 | `SingleFlowRouter` + `MSTSinkResolver` | implicit (Braun & Willett 2013), Δt = 20 kyr |
# | fastscapelib, quagmire3 mesh | the quagmire3 triangles (`TriMesh`) | `SingleFlowRouter` + `MSTSinkResolver` | implicit, Δt = 20 kyr |
# | quagmire3 | the same raster points, Delaunay triangles | steepest receiver, downstream slope, KSP accumulation | explicit mid-point steps, Δt = ½ `estimate_dt()` |
#
# **Measures.**
#
# - the fitted $k_s$ and $\theta$ against the analytic ones;
# - maximum and mean elevation;
# - hypsometry;
# - the approach to steady state;
# - cost.

# %%
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nm_utils import (fs, raster_points, quagmire3_on_points, fs_trimesh_like, Timer, print_table, FIG_DIR,
                      steady_state_law, hypsometry, core_mask, fill_pits)
from quagmire3 import ErosionDepositionPrecipitation

L, NX = 100.0e3, 101
DX = L / (NX - 1)
U, K, M, N = 1.0e-3, 2.0e-5, 0.4, 1.0
T_MAX, DT_FS = 20.0e6, 2.0e4
x, y = raster_points(NX, NX, DX)
noise = np.random.default_rng(42).random(x.size)
edge = (x < 1) | (y < 1) | (x > L - 1) | (y > L - 1)
noise[edge] = 0.0
ks_exact, theta_exact = (U / K) ** (1 / N), M / N


def run_fastscape(grid, h0, dt=DT_FS, t_max=T_MAX):
    """Implicit FastScape steps until max |dh/dt| < 1e-3 U."""
    graph = fs.FlowGraph(grid, [fs.SingleFlowRouter(), fs.MSTSinkResolver()])
    spl = fs.SPLEroder(graph, K, M, N, 1e-5)
    core = core_mask(grid).reshape(grid.shape)
    h = np.asarray(h0, dtype=float).reshape(grid.shape).copy()
    uplift = np.where(core, U, 0.0)
    t, history, timer = 0.0, [], Timer()
    with timer:
        while t < t_max:
            h_old = h.copy()
            h = h + uplift * dt
            graph.update_routes(h)
            area = graph.accumulate(1.0)
            h = h - spl.erode(h, area, dt)
            t += dt
            history.append((t, float(h.mean()), float(h.max())))
            if np.max(np.abs(h - h_old)) / dt < 1e-3 * U:
                break
    graph.update_routes(h)
    area = graph.accumulate(1.0)
    impl = graph.impl()
    rec = impl.receivers[:, 0]
    dist = impl.receivers_distance[:, 0]
    hf = h.ravel()
    slope = np.where(rec != np.arange(hf.size), (hf - hf[rec]) / np.where(dist > 0, dist, 1), 0.0)
    return {"h": hf, "A": np.asarray(area).ravel(), "S": slope, "core": core.ravel(), "t": t,
            "steps": len(history), "history": np.array(history), "time": timer.total}


# %% [markdown]
# ## fastscapelib on the raster and on the quagmire3 mesh

# %%
# one pit-free initial surface for all runs (swamp-filled noise)
sp, order = quagmire3_on_points(x, y, edge, lambda xx, yy: np.zeros_like(xx), downhill_neighbours=1,
                           neighbour_rule="slope")
noise_graph = np.zeros(sp.npoints)
noise_graph[order] = noise
sp._set_height(noise_graph)
fill_pits(sp)
noise_graph = sp._graph_values(sp.topography).copy()
noise = noise_graph[order]
tri = fs_trimesh_like(sp)

raster = fs.RasterGrid([NX, NX], [DX, DX], fs.NodeStatus.FIXED_VALUE)
res = {"fastscapelib, raster (D8)": run_fastscape(raster, noise)}
res["fastscapelib, quagmire3 mesh"] = run_fastscape(tri, noise_graph)

# %% [markdown]
# ## quagmire3 (explicit), on the same triangles

# %%
sp._set_height(noise_graph)
ed = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=M, n=N, d=0.0, erodibility=K,
                                    uplift=U * sp.mask.sym[0])
t, history, timer, filled = 0.0, [], Timer(), 0
with timer:
    while t < T_MAX:
        h_old = sp._graph_values(sp.topography).copy()
        dt = 0.5 * ed.estimate_dt()
        ed.solve(timestep=dt)
        filled += fill_pits(sp) > 0          # quagmire3 has no sink resolver in its erosion models
        t += dt
        h = sp._graph_values(sp.topography)
        history.append((t, float(h.mean()), float(h.max())))
        if np.max(np.abs(h - h_old)) / dt < 1e-3 * U:
            break
ed.update_rates()
res["quagmire3"] = {"h": sp._graph_values(sp.topography), "A": sp._graph_values(ed.discharge),
               "S": ed.slope_values(), "core": np.asarray(sp.bmask), "t": t, "steps": len(history),
               "history": np.array(history), "time": timer.total, "filled": filled}
print(f"quagmire3: steps with pits filled: {filled} of {len(history)}")

# %% [markdown]
# ## Results

# %%
rows = []
for label, r in res.items():
    channel = r["core"] & (r["A"] > 20 * DX**2)
    ks, theta = steady_state_law(r["A"], r["S"], channel)
    law = np.abs(K * r["A"][channel] ** M * r["S"][channel] ** N / U - 1)
    rows.append((label, r["steps"], f"{r['t'] / 1e6:.2f}", f"{r['time']:.1f}", f"{ks:.1f}", f"{theta:.3f}",
                 f"{np.median(law):.1e}", f"{r['h'].max():.0f}", f"{r['h'].mean():.0f}"))
print_table(("run", "steps", "t end (Myr)", "wall (s)", "k_s fit", "theta fit", "median |K A^m S/U - 1|",
             "max h (m)", "mean h (m)"), rows)
print(f"analytic: k_s = {ks_exact:.1f}, theta = {theta_exact:.3f}")

# %% [markdown]
# **Initial surface.** All runs start from the same swamp-filled noise. During the
# quagmire3 run any pit is swamp-filled after the step: that was needed in 42 of 3902
# steps. fastscapelib's `MSTSinkResolver` instead routes water across depressions
# inside every step.
#
# **Run length.** All runs go to 20 Myr, well past the response time. The stopping
# test, $\max|\partial_t h| < 10^{-3}U$, is not met because of round-off-level
# flickering of a few nodes.
#
# **The slope–area law.** All three runs reach the analytic steady state:
#
# | | fastscapelib, raster D8 | fastscapelib, quagmire3 mesh | quagmire3 |
# |---|---|---|---|
# | fitted $k_s$ (exact 50.0) | 50.0 | 50.1 | 49.8 |
# | fitted $\theta$ (exact 0.400) | 0.400 | 0.400 | 0.400 |
# | median $\lvert K A^m S / U - 1\rvert$ | 3e-15 | 2e-5 | 5e-6 |
#
# **Relief.** The codes differ in network geometry (8 directions on the raster,
# about 6 neighbours on triangles), so the relief differs by a few percent:
#
# | | fastscapelib, raster D8 | fastscapelib, quagmire3 mesh | quagmire3 |
# |---|---|---|---|
# | maximum height | 1923 m | 1898 m | 1945 m |
# | mean height | 734 m | 732 m | 740 m |
#
# **Cost.**
#
# | | steps | wall time |
# |---|---|---|
# | fastscapelib, implicit 20 kyr steps | 1000 | 1.5–1.8 s |
# | quagmire3, explicit steps (about 5 kyr each) | 3902 | 158 s (1300 s before the faster rebuild of 2026-11-29) |
#
# Each quagmire3 step rebuilds the network twice (mid-point scheme), plus a pit check.
# An implicit stack solve would make quagmire3's step size free as well. That is the
# Braun & Willett algorithm, and it is the main gap NM2 exposes.

# %% [markdown]
# ## Figures

# %%
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
for ax, (label, r) in zip(axes[0], res.items()):
    if label.startswith("fastscapelib, raster"):
        im = ax.imshow(r["h"].reshape(NX, NX), origin="lower", extent=(0, L / 1e3, 0, L / 1e3), cmap="terrain")
    else:
        c = np.asarray(sp.coords) / 1e3
        im = ax.tripcolor(c[:, 0], c[:, 1], sp.simplices, r["h"], cmap="terrain", shading="gouraud")
    ax.set_aspect("equal")
    ax.set_title(f"{label}\nsteady state, max {r['h'].max():.0f} m", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8, label="h (m)")
ax = axes[1, 0]
for label, r in res.items():
    channel = r["core"] & (r["A"] > DX**2)
    ax.loglog(r["A"][channel], r["S"][channel], ".", ms=2, alpha=0.4, label=label)
AA = np.logspace(np.log10(DX**2), np.log10(L**2 / 4), 50)
ax.loglog(AA, ks_exact * AA ** -theta_exact, "k-", lw=1.5, label="S = (U/K) A^-m")
ax.set_xlabel("drainage area A (m²)")
ax.set_ylabel("slope S")
ax.set_title("Steady-state slope-area relation")
ax.legend(fontsize=7)
ax = axes[1, 1]
for label, r in res.items():
    lv, frac = hypsometry(r["h"][r["core"]])
    ax.plot(frac, lv, label=label)
ax.set_xlabel("fraction of area above")
ax.set_ylabel("relative height")
ax.set_title("Hypsometry at steady state")
ax.legend(fontsize=7)
ax = axes[1, 2]
for label, r in res.items():
    hst = r["history"]
    ax.plot(hst[:, 0] / 1e6, hst[:, 1], label=f"{label}: mean")
    ax.plot(hst[:, 0] / 1e6, hst[:, 2], "--", color=ax.lines[-1].get_color(), lw=0.8)
ax.set_xlabel("time (Myr)")
ax.set_ylabel("elevation (m): mean (solid), max (dashed)")
ax.set_title("Approach to steady state")
ax.legend(fontsize=7)
fig.savefig(f"{FIG_DIR}/NM2_steady_state.png", dpi=130, bbox_inches="tight")
plt.close(fig)
