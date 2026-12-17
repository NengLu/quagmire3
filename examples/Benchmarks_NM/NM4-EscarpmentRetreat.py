# %% [markdown]
# # NM4: escarpment retreat — quagmire3 against fastscapelib on the same mesh
#
# A practical FastScape-style experiment: a passive-margin escarpment.
#
# **Setup.**
#
# - A 1000 m plateau, 100 km × 50 km, with 1 m of noise.
# - The coast at $x = 0$ is fixed at sea level (the only outlet); the other edges
#   are closed.
# - The plateau is eroded by the stream power law $\partial_t h = -K A^m S^n$
#   ($m = 0.4$, $n = 1$, $K = 5\times10^{-6}$), with no uplift, for 10 Myr.
# - A drainage network cuts back into the plateau from the coast, and the
#   escarpment retreats.
#
# **Same mesh, same routing.** Both codes run on exactly the same triangles with
# the same steepest-descent receivers (NM1 shows they are identical). So the only
# difference is the time integration:
#
# - **fastscapelib:** implicit (Braun & Willett 2013), Δt = 20 kyr; on `TriMesh`,
#   with `SingleFlowRouter` and `MSTSinkResolver`.
# - **quagmire3:** explicit mid-point steps with the upwind (downstream) slope,
#   Δt = ½ `estimate_dt()`.
#
# **Measures.**
#
# - the mean position of the escarpment (the 500 m contour) against time;
# - the eroded volume;
# - the maps at 2, 5 and 10 Myr;
# - the cost.
#
# For $n = 1$ both schemes are first-order accurate in time, so they should agree
# to within the time-step error.

# %%
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nm_utils import fs, raster_points, quagmire3_on_points, fs_trimesh_like, fill_pits, Timer, print_table, FIG_DIR
from quagmire3 import ErosionDepositionPrecipitation

LX, LY, DX = 100.0e3, 50.0e3, 1.0e3
K, M, N = 5.0e-6, 0.4, 1.0
SNAPSHOTS = (2.0e6, 5.0e6, 10.0e6)
nx, ny = int(LX / DX) + 1, int(LY / DX) + 1
x, y = raster_points(nx, ny, DX)
coast = x < 1.0
h0 = np.where(coast, 0.0, 1000.0 + np.random.default_rng(7).random(x.size))

sp, order = quagmire3_on_points(x, y, coast, lambda xx, yy: np.zeros_like(xx), downhill_neighbours=1,
                           neighbour_rule="slope")
h0_graph = np.zeros(sp.npoints)
h0_graph[order] = h0
# the noisy plateau is full of closed depressions: start both codes from the same swamp-filled surface
sp._set_height(h0_graph)
fill_pits(sp)
h0_graph = sp._graph_values(sp.topography).copy()
c = np.asarray(sp.coords)
tri = fs_trimesh_like(sp)
area_node = np.asarray(sp.area)


def escarpment_position(h):
    """Mean x of the 500 m contour along the rows (first node above 500 m, from the coast)."""
    hr = np.zeros(x.size)
    hr[:] = h[order]
    hr = hr.reshape(ny, nx)
    pos = []
    for row in hr[1:-1]:
        above = np.where(row > 500.0)[0]
        pos.append(above[0] * DX if above.size else LX)
    return float(np.mean(pos))


def eroded_volume(h):
    return float(np.sum((h0_graph - h) * area_node))


# %% [markdown]
# ## fastscapelib (implicit)

# %%
def run_fastscape(dt=2.0e4):
    graph = fs.FlowGraph(tri, [fs.SingleFlowRouter(), fs.MSTSinkResolver()])
    spl = fs.SPLEroder(graph, K, M, N, 1e-5)
    h, t, hist, snaps, timer = h0_graph.copy(), 0.0, [], {}, Timer()
    with timer:
        for target in SNAPSHOTS:
            while t < target - 1e-6:
                step = min(dt, target - t)
                graph.update_routes(h)
                area = graph.accumulate(1.0)
                h = h - spl.erode(h, area, step)
                t += step
                hist.append((t, escarpment_position(h), eroded_volume(h)))
            snaps[target] = h.copy()
    return np.array(hist), snaps, timer.total, len(hist)


fs_hist, fs_snaps, fs_time, fs_steps = run_fastscape()
fs_hist_fine, fs_snaps_fine, fs_time_fine, fs_steps_fine = run_fastscape(dt=2.0e3)

# %% [markdown]
# ## quagmire3 (explicit)

# %%
sp._set_height(h0_graph)
ed = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=M, n=N, d=0.0, erodibility=K)
t, uw_hist, uw_snaps, timer = 0.0, [], {}, Timer()
with timer:
    for target in SNAPSHOTS:
        while t < target - 1e-6:
            dt = min(0.5 * ed.estimate_dt(), target - t)
            ed.solve(timestep=dt)
            fill_pits(sp)                   # quagmire3's erosion models do not route across pits
            t += dt
            h = sp._graph_values(sp.topography)
            uw_hist.append((t, escarpment_position(h), eroded_volume(h)))
        uw_snaps[target] = sp._graph_values(sp.topography).copy()
uw_hist = np.array(uw_hist)

# %% [markdown]
# ## Results

# %%
rows = []
for label, hist, snaps, wall, steps in (("fastscapelib, dt = 20 kyr", fs_hist, fs_snaps, fs_time, fs_steps),
                                        ("fastscapelib, dt = 2 kyr", fs_hist_fine, fs_snaps_fine, fs_time_fine,
                                         fs_steps_fine),
                                        ("quagmire3 (explicit)", uw_hist, uw_snaps, timer.total, len(uw_hist))):
    cells = [f"{np.interp(T, hist[:, 0], hist[:, 1]) / 1e3:.1f}" for T in SNAPSHOTS]
    vol = [f"{np.interp(T, hist[:, 0], hist[:, 2]) / 1e12:.3f}" for T in SNAPSHOTS]
    rows.append((label, steps, f"{wall:.1f}", *cells, *vol))
print_table(("run", "steps", "wall (s)", *(f"escarpment x at {T / 1e6:.0f} Myr (km)" for T in SNAPSHOTS),
             *(f"eroded at {T / 1e6:.0f} Myr (1e12 m3)" for T in SNAPSHOTS)), rows)
diff = {T: float(np.sqrt(np.mean((uw_snaps[T] - fs_snaps_fine[T]) ** 2))) for T in SNAPSHOTS}
print("RMS |h_quagmire3 - h_fastscapelib(2 kyr)| (m):", {f"{T / 1e6:.0f} Myr": f"{v:.1f}" for T, v in diff.items()})

# %% [markdown]
# **Same answer.** The escarpment retreats at the same rate in both codes:
#
# | | 2 Myr | 5 Myr | 10 Myr |
# |---|---|---|---|
# | escarpment position, fastscapelib (2 kyr steps) | 8.7 km | 44.9 km | 98.3 km |
# | escarpment position, quagmire3 | 8.8 km | 46.3 km | 99.1 km |
#
# The eroded volumes agree to 1–4 %. The implicit 20 kyr steps of fastscapelib give
# almost the same result as 2 kyr steps: for $n = 1$ the implicit scheme is accurate
# even at large steps.
#
# **The maps.** These differ in detail (RMS height difference 75–165 m). The
# networks branch differently from the same noise; mean quantities agree.
#
# **Depressions matter.** A first version of this test let quagmire3 erode the noisy
# plateau without filling its pits. Water then stopped in thousands of 1 m
# depressions, and the escarpment retreated only half as far by 2 Myr (39.6 km
# against fastscapelib's 79 km, at a larger K). fastscapelib's `MSTSinkResolver`
# routes water across depressions inside every step; quagmire3's erosion models do not.
# Here the initial surface is swamp-filled and any new pit is filled after each
# quagmire3 step (`nm_utils.fill_pits`).
#
# **Cost.**
#
# | | steps | wall time |
# |---|---|---|
# | fastscapelib, implicit 20 kyr steps | 500 | 0.5 s |
# | quagmire3, explicit steps | 394 | 35 s (311 s before the faster rebuild of 2026-11-29) |
#
# quagmire3's time goes on network rebuilds and on the pit-filling passes. A sink
# resolver inside the routing, and an implicit incision step, are the two features
# quagmire3 lacks here.

# %% [markdown]
# ## Figure

# %%
fig, axes = plt.subplots(2, 3, figsize=(16, 6.2))
for col, T in enumerate(SNAPSHOTS):
    for row, (label, snaps) in enumerate((("fastscapelib (2 kyr)", fs_snaps_fine), ("quagmire3", uw_snaps))):
        ax = axes[row, col]
        im = ax.tripcolor(c[:, 0] / 1e3, c[:, 1] / 1e3, sp.simplices, snaps[T], cmap="terrain", vmin=0, vmax=1000,
                          shading="gouraud")
        ax.set_aspect("equal")
        ax.set_title(f"{label}, {T / 1e6:.0f} Myr", fontsize=10)
fig.colorbar(im, ax=axes, shrink=0.6, label="h (m)")
fig.savefig(f"{FIG_DIR}/NM4_escarpment_maps.png", dpi=120, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for label, hist, style in (("fastscapelib, dt = 20 kyr", fs_hist, "--"), ("fastscapelib, dt = 2 kyr", fs_hist_fine, "-"),
                           ("quagmire3 (explicit)", uw_hist, ":")):
    axes[0].plot(hist[:, 0] / 1e6, hist[:, 1] / 1e3, style, lw=2, label=label)
    axes[1].plot(hist[:, 0] / 1e6, hist[:, 2] / 1e12, style, lw=2, label=label)
axes[0].set_xlabel("time (Myr)")
axes[0].set_ylabel("mean escarpment position (km)")
axes[1].set_xlabel("time (Myr)")
axes[1].set_ylabel("eroded volume (1e12 m³)")
for ax in axes:
    ax.legend(fontsize=8)
fig.suptitle("NM4. Escarpment retreat on the same mesh")
fig.savefig(f"{FIG_DIR}/NM4_escarpment_retreat.png", dpi=140, bbox_inches="tight")
plt.close(fig)
