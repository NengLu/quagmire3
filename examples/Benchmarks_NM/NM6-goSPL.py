# %% [markdown]
# # NM6: quagmire3 against goSPL on the same mesh
#
# goSPL (Salles et al.) is the PETSc-based global/regional LEM closest to quagmire3 in
# design: unstructured meshes, MPI, and an implicit, IDA-type flow accumulation
# solved with PETSc. It runs here in the same Python environment as underworld3,
# on **the triangles of the quagmire3 surface** (written to goSPL's `npdata` file),
# with the same initial surface, uplift and erosion law.
#
# **goSPL, as configured** (technical guide v2026.7):
#
# - flow: `flowdir` receivers (1 = single direction, up to 6 = multiple direction);
#   drainage area from $W q = b$ (FGMRES + block Jacobi, warm start);
#   depressions by priority flood;
# - stream power $E = K (\bar P A)^m S^n$, solved **implicitly**;
# - deposition $G$ (Yuan-type), optional;
# - boundaries `bc` (N, E, S, W): `f` = fixed base level, `w` = wall.
#
# **Cases.**
#
# - **6a. Uplift against erosion to steady state** (NM2's experiment, 51² nodes):
#   quagmire3, goSPL with one receiver, and goSPL with 6 receivers. The analytic
#   reference is the slope–area law $S = (U/K)A^{-m}$.
# - **6b. Escarpment retreat** (NM4's experiment, same mesh and initial plateau):
#   goSPL against fastscapelib, and the quagmire3 results of NM4.
# - **6c. Erosion–deposition** with $G = 1$ (NM5's analytic steady state
#   $S = (1+G)(U/K)A^{-m}$): goSPL against quagmire3.
#
# **Cost and phase profile.** goSPL's own phase timer is compared with quagmire3.

# %%
import os
import glob
import time

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nm_utils import (fs, raster_points, quagmire3_on_points, fs_trimesh_like, fill_pits, Timer, print_table, FIG_DIR,
                      steady_state_law, hypsometry, HERE)
from quagmire3 import ErosionDepositionPrecipitation
from gospl.model import Model as GosplModel

WORK = os.path.join(HERE, "NM6_work")
os.makedirs(WORK, exist_ok=True)


def gospl_inputs(tag, sp, h0, uplift, t_end, dt, tout, K, m, n=1.0, G=0.0, flowdir=1, bc="ffff", nodep=True):
    """Write goSPL's mesh, uplift map and YAML for a run on the quagmire3 triangles; returns the YAML path."""
    c = np.asarray(sp.coords)
    base = os.path.join(WORK, tag)
    np.savez(base + "_mesh.npz", v=np.column_stack((c[:, 0], c[:, 1], np.zeros(len(c)))),
             c=np.asarray(sp.simplices), z=h0)
    tect = ""
    if uplift is not None:
        np.savez(base + "_uplift.npz", t=uplift)
        tect = (f"tectonics:\n  - start: 0.\n    end: {t_end}\n    upsub: ['{base}_uplift','t']\n")
    yml = base + ".yml"
    with open(yml, "w") as f:
        f.write(f"""name: {tag}
domain:
  npdata: ['{base}_mesh','v','c','z']
  flowdir: {flowdir}
  bc: '{bc}'
  nodep: {nodep}
time:
  start: 0.
  end: {t_end}
  dt: {dt}
  tout: {tout}
spl:
  K: {K}
  m: {m}
  n: {n}
  d: 0.
  G: {G}
diffusion:
  hillslopeKa: 0.
  hillslopeKm: 0.
sea:
  position: -1.e5
climate:
  - start: 0.
    uniform: 1.0
{tect}output:
  dir: '{base}_out'
  makedir: False
""")
    return yml


def run_gospl(yml, npoints):
    """Run goSPL; returns final heights and discharge in quagmire3 graph order, the wall time and the phase profile."""
    t0 = time.perf_counter()
    model = GosplModel(yml, verbose=False, profile=True)
    t1 = time.perf_counter()
    model.runProcesses()
    t2 = time.perf_counter()
    h = np.zeros(npoints)
    q = np.zeros(npoints)
    h[model.locIDs] = model.hLocal.getArray()
    q[model.locIDs] = model.FAL.getArray()
    stats = model.profiler.reduce(total_wall=t2 - t1)
    locIDs = np.asarray(model.locIDs).copy()
    outdir = model.outputDir
    model.destroy()
    return {"h": h, "Q": q, "setup": t1 - t0, "run": t2 - t1, "profile": stats, "locIDs": locIDs, "outdir": outdir}


def gospl_snapshots(outdir, locIDs, npoints):
    """Heights of every goSPL output (h5/gospl.<k>.p0.h5, serial), in quagmire3 graph order."""
    snaps = []
    for path in sorted(glob.glob(os.path.join(outdir, "h5", "gospl.*.p0.h5")),
                       key=lambda p: int(p.split(".")[-3])):
        with h5py.File(path, "r") as f:
            h = np.zeros(npoints)
            h[locIDs] = f["elev"][:, 0]
            snaps.append(h)
    return snaps


def steepest_slope_area(sp, h, area_field=None):
    """Steepest receiver slope and (single-flow) drainage area of the surface h on the quagmire3 mesh."""
    sp._set_height(h)
    S = sp.downstream_slope()
    A = sp._graph_values(sp.upstream_area) if area_field is None else area_field
    return A, S


# %% [markdown]
# ## 6a. Uplift against stream power to steady state

# %%
L, NX = 100.0e3, 51
DX = L / (NX - 1)
U, K, M = 1.0e-3, 2.0e-5, 0.4
T_END = 20.0e6
x, y = raster_points(NX, NX, DX)
edge = (x < 1) | (y < 1) | (x > L - 1) | (y > L - 1)
sp, order = quagmire3_on_points(x, y, edge, lambda a, b: np.zeros_like(a), downhill_neighbours=1, neighbour_rule="slope")
noise = np.zeros(sp.npoints)
noise[order] = np.where(edge, 0.0, np.random.default_rng(42).random(x.size))
sp._set_height(noise)
fill_pits(sp)
h0 = sp._graph_values(sp.topography).copy()
interior = np.asarray(sp.bmask)
uplift = np.where(interior, U, 0.0)

res_a = {}
for label, flowdir in (("goSPL, 1 receiver", 1), ("goSPL, 6 receivers (MFD)", 6)):
    yml = gospl_inputs(f"steady_fd{flowdir}", sp, h0, uplift, T_END, 2.0e4, T_END, K, M, flowdir=flowdir)
    r = run_gospl(yml, sp.npoints)
    A, S = steepest_slope_area(sp, r["h"])
    r.update({"A": A, "S": S, "steps": int(T_END / 2.0e4)})
    res_a[label] = r

# quagmire3, explicit
sp._set_height(h0)
ed = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=M, n=1.0, d=0.0, erodibility=K, uplift=U * sp.mask.sym[0])
t, steps, timer = 0.0, 0, Timer()
with timer:
    while t < T_END - 1e-6:
        dt = min(0.5 * ed.estimate_dt(), T_END - t)
        ed.solve(timestep=dt)
        fill_pits(sp)
        t += dt
        steps += 1
h_uw = sp._graph_values(sp.topography).copy()
A, S = steepest_slope_area(sp, h_uw)
res_a["quagmire3 (explicit)"] = {"h": h_uw, "A": A, "S": S, "run": timer.total, "setup": 0.0, "steps": steps}

def law_ratio(r, G=0.0):
    """K A^m S / ((1+G) U) at the channel nodes (steepest slope, single-flow area): 1 at the analytic steady state."""
    ch = interior & (r["A"] > 20 * DX**2)
    return K * r["A"][ch] ** M * r["S"][ch] / ((1 + G) * U)


rows = []
for label, r in res_a.items():
    q = law_ratio(r)
    rows.append((label, r["steps"], f"{r['run']:.1f}", f"{np.median(q):.4f}",
                 f"{np.percentile(q, 10):.3f} – {np.percentile(q, 90):.3f}",
                 f"{r['h'].max():.0f}", f"{r['h'][interior].mean():.0f}"))
print_table(("run", "steps", "wall (s)", "median K A^m S/U (exact 1)", "10–90 % range", "max h (m)", "mean h (m)"),
            rows)

# %% [markdown]
# **Steady state (2,601 nodes, 20 Myr).**
#
# | | median $K A^m S/U$ (exact 1) | 10–90 % range | max h | mean h | steps | wall time |
# |---|---|---|---|---|---|---|
# | goSPL, 1 receiver | 1.003 | 0.993–1.055 | 1839 m | 731 m | 1000 | 7.1 s |
# | goSPL, 6 receivers | 1.001 | 0.964–1.155 | 1792 m | 722 m | 1000 | 13.8 s |
# | quagmire3 | 1.000 | 1.000–1.000 | 1668 m | 684 m | 1676 | 15 s (66 s before the faster rebuild) |
#
# - **The law.** The channels of both codes follow $S = (U/K)A^{-m}$. In this
#   check the slope is measured to the steepest receiver and $A$ is the
#   single-flow area on the quagmire3 mesh.
# - **quagmire3** satisfies it to round-off, because its model slope *is* that slope.
# - **goSPL** satisfies it in the median. Its node-by-node scatter comes from its
#   own receiver weighting, and from priority-flood flats.
# - **Relief.** goSPL is about 10 % higher. The channels agree, so the difference
#   comes from the low-area nodes near divides, which the law does not constrain.
#
# **Cost.** goSPL takes 7 ms per implicit 20 kyr step. Its phase profile (below;
# the phases are nested) shows that the drainage-area KSP itself is a small part
# (`flow_ksp`, 5 %). Most of `flow` is priority-flood depression filling
# (`flow_fill`, 59 %) and receivers (`flow_dir`, 13 %). The erosion solve is 16 %.

# %%
prof = res_a["goSPL, 1 receiver"]["profile"]
phase_rows = []
if prof:
    total = prof["__meta__"]["total_wall"] if prof.get("__meta__") else None
    for name, v in sorted(((k, v) for k, v in prof.items() if k != "__meta__"), key=lambda kv: -kv[1]["mean"]):
        phase_rows.append((name, f"{v['mean']:.3f}", f"{1e3 * v['mean'] / 1000:.2f}",
                           f"{100 * v['mean'] / total:.0f} %" if total else ""))
    print_table(("goSPL phase (1 receiver, 1000 steps; phases are nested)", "total (s)", "per step (ms)", "share"), phase_rows)

# %% [markdown]
# ## 6b. Escarpment retreat (NM4)
#
# A 1000 m plateau, 100 × 50 km, with the coast at x = 0 fixed and the other edges
# closed. Stream power with $K = 5\times10^{-6}$, $m = 0.4$, $n = 1$, for 10 Myr, on
# the NM4 mesh from the same swamp-filled initial surface.
#
# - **goSPL:** `bc = 'wwwf'` (walls on N, E, S; West fixed).
# - **fastscapelib:** NM4's configuration.
# - **quagmire3:** NM4's numbers are quoted (an identical, deterministic setup).

# %%
LX, LY, DXB = 100.0e3, 50.0e3, 1.0e3
KB = 5.0e-6
nx, ny = int(LX / DXB) + 1, int(LY / DXB) + 1
xb, yb = raster_points(nx, ny, DXB)
coast = xb < 1.0
spb, orderb = quagmire3_on_points(xb, yb, coast, lambda a, b: np.zeros_like(a), downhill_neighbours=1,
                             neighbour_rule="slope")
h0b = np.zeros(spb.npoints)
h0b[orderb] = np.where(coast, 0.0, 1000.0 + np.random.default_rng(7).random(xb.size))
spb._set_height(h0b)
fill_pits(spb)
h0b = spb._graph_values(spb.topography).copy()
SNAPS = (2.0e6, 5.0e6, 10.0e6)


def escarpment_position(h):
    hr = np.zeros(xb.size)
    hr[:] = h[orderb]
    hr = hr.reshape(ny, nx)
    pos = []
    for row in hr[1:-1]:
        above = np.where(row > 500.0)[0]
        pos.append(above[0] * DXB if above.size else LX)
    return float(np.mean(pos))


yml = gospl_inputs("escarpment", spb, h0b, None, 10.0e6, 2.0e4, 1.0e6, KB, M, bc="wwwf")
rb = run_gospl(yml, spb.npoints)
snaps = gospl_snapshots(rb["outdir"], rb["locIDs"], spb.npoints)       # t = 0, 1, ..., 10 Myr
gospl_pos = {T: escarpment_position(snaps[int(round(T / 1e6))]) for T in SNAPS}
area_b = np.asarray(spb.area)
gospl_vol = {T: float(np.sum((h0b - snaps[int(round(T / 1e6))]) * area_b)) for T in SNAPS}

tri = fs_trimesh_like(spb)
graph = fs.FlowGraph(tri, [fs.SingleFlowRouter(), fs.MSTSinkResolver()])
spl = fs.SPLEroder(graph, KB, M, 1.0, 1e-5)
h, t, fs_pos, fs_vol, fs_snap, timer_fs = h0b.copy(), 0.0, {}, {}, {}, Timer()
with timer_fs:
    for T in SNAPS:
        while t < T - 1e-6:
            graph.update_routes(h)
            h = h - spl.erode(h, graph.accumulate(1.0), 2.0e4)
            t += 2.0e4
        fs_pos[T], fs_vol[T], fs_snap[T] = escarpment_position(h), float(np.sum((h0b - h) * area_b)), h.copy()
quagmire3_nm4 = {"pos": {2e6: 8.8e3, 5e6: 46.3e3, 10e6: 99.1e3}, "vol": {2e6: 0.660e12, 5e6: 2.564e12, 10e6: 4.815e12},
            "wall": 35.2}            # NM4 on 2026-11-29 (311 s before the faster rebuild)
rows = [("goSPL (implicit, 20 kyr)", f"{rb['run']:.1f}", *(f"{gospl_pos[T] / 1e3:.1f}" for T in SNAPS),
         *(f"{gospl_vol[T] / 1e12:.3f}" for T in SNAPS)),
        ("fastscapelib (implicit, 20 kyr)", f"{timer_fs.total:.1f}", *(f"{fs_pos[T] / 1e3:.1f}" for T in SNAPS),
         *(f"{fs_vol[T] / 1e12:.3f}" for T in SNAPS)),
        ("quagmire3 (explicit; NM4)", f"{quagmire3_nm4['wall']:.0f}", *(f"{quagmire3_nm4['pos'][T] / 1e3:.1f}" for T in SNAPS),
         *(f"{quagmire3_nm4['vol'][T] / 1e12:.3f}" for T in SNAPS))]
print_table(("run", "wall (s)", *(f"escarpment at {T / 1e6:.0f} Myr (km)" for T in SNAPS),
             *(f"eroded at {T / 1e6:.0f} Myr (1e12 m3)" for T in SNAPS)), rows)

# **Escarpment (same mesh, 10 Myr).** All three codes give the same retreat, to
# within about 2 km, and the same eroded volume, to within 1–2 %:
#
# | | 2 Myr | 5 Myr | 10 Myr | wall time |
# |---|---|---|---|---|
# | goSPL | 8.1 km | 44.7 km | 97.2 km | 7.8 s |
# | fastscapelib | 8.6 km | 44.9 km | 98.7 km | 0.3 s |
# | quagmire3 | 8.8 km | 46.3 km | 99.1 km | 35 s (311 s before the faster rebuild) |
#
# goSPL and fastscapelib route across depressions inside each step; quagmire3 fills
# them after each step.

# %% [markdown]
# ## 6c. Erosion–deposition with G = 1 (NM5's analytic steady state)

# %%
res_c = {}
for G in (0.0, 1.0):
    yml = gospl_inputs(f"dep_G{G:g}", sp, h0, uplift, T_END, 2.0e4, T_END, K, M, G=G, nodep=(G == 0.0))
    r = run_gospl(yml, sp.npoints)
    A, S = steepest_slope_area(sp, r["h"])
    res_c[("goSPL", G)] = {"h": r["h"], "A": A, "S": S, "run": r["run"]}
for G in (0.0, 1.0):
    sp._set_height(h0)
    ed = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=M, n=1.0, d=0.0, erodibility=K, G=G,
                                        uplift=U * sp.mask.sym[0])
    t, timer = 0.0, Timer()
    with timer:
        while t < T_END - 1e-6:
            dt = min(0.5 * ed.estimate_dt(), T_END - t)
            ed.solve(timestep=dt)
            fill_pits(sp)
            t += dt
    hh = sp._graph_values(sp.topography).copy()
    A, S = steepest_slope_area(sp, hh)
    res_c[("quagmire3", G)] = {"h": hh, "A": A, "S": S, "run": timer.total}
rows = []
for (code, G), r in res_c.items():
    q = law_ratio(r) 
    r0 = res_c[(code, 0.0)]
    rows.append((code, G, f"{r['run']:.1f}", f"{np.median(q):.3f}", f"{1 + G:.0f}",
                 f"{np.percentile(q, 10):.3f} – {np.percentile(q, 90):.3f}", f"{r['h'].max() / r0['h'].max():.3f}"))
print_table(("code", "G", "wall (s)", "median K A^m S/U", "analytic 1+G", "10–90 % range", "max h / max h(G=0)"),
            rows)

# %% [markdown]
# **Deposition (G = 1).** goSPL's channels steepen by the factor $1 + G$ (median
# 1.985; 10–90 %: 1.90–2.35), so its Yuan-type deposition has the same steady
# state as quagmire3's (exactly 2.000).
#
# **Relief.** The relief ratio differs: 1.65 in goSPL, 2.13 in quagmire3. goSPL also
# deposits in depressions and flats, which quagmire3 does not.
#
# **Cost.** With deposition on, goSPL's step is about 5× more expensive: its
# sediment (`sed`) and marine (`sea`) phases run every step.

# %% [markdown]
# ## Figures

# %%
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
c = np.asarray(sp.coords) / 1e3
for ax, (label, r) in zip(axes[0], res_a.items()):
    im = ax.tripcolor(c[:, 0], c[:, 1], sp.simplices, r["h"], cmap="terrain", shading="gouraud")
    ax.set_aspect("equal")
    ax.set_title(f"6a. {label}\n20 Myr, max {r['h'].max():.0f} m", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8, label="h (m)")
ax = axes[1, 0]
for label, r in res_a.items():
    ch = interior & (r["A"] > DX**2)
    ax.loglog(r["A"][ch], r["S"][ch], ".", ms=2, alpha=0.5, label=label)
AA = np.logspace(np.log10(DX**2), np.log10(L**2 / 4), 50)
ax.loglog(AA, U / K * AA ** -M, "k-", lw=1.5, label="S = (U/K) A^-m")
ax.set_xlabel("drainage area A (m²)")
ax.set_ylabel("steepest slope S")
ax.set_title("6a. Slope-area at steady state")
ax.legend(fontsize=7)
ax = axes[1, 1]
for label, r in res_a.items():
    lv, frac = hypsometry(r["h"][interior])
    ax.plot(frac, lv, label=label)
ax.set_xlabel("fraction of area above")
ax.set_ylabel("relative height")
ax.set_title("6a. Hypsometry")
ax.legend(fontsize=7)
ax = axes[1, 2]
T = np.array(SNAPS) / 1e6
ax.plot(T, [gospl_pos[s] / 1e3 for s in SNAPS], "o-", label="goSPL")
ax.plot(T, [fs_pos[s] / 1e3 for s in SNAPS], "s--", label="fastscapelib")
ax.plot(T, [quagmire3_nm4["pos"][s] / 1e3 for s in SNAPS], "^:", label="quagmire3 (NM4)")
ax.set_xlabel("time (Myr)")
ax.set_ylabel("mean escarpment position (km)")
ax.set_title("6b. Escarpment retreat, same mesh")
ax.legend(fontsize=8)
fig.savefig(f"{FIG_DIR}/NM6_gospl.png", dpi=130, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(2, 3, figsize=(16, 6.2))
cb = np.asarray(spb.coords) / 1e3
for col, Tm in enumerate(SNAPS):
    for row, (label, hh) in enumerate((("goSPL", snaps[int(round(Tm / 1e6))]), ("fastscapelib", fs_snap[Tm]))):
        ax = axes[row, col]
        im = ax.tripcolor(cb[:, 0], cb[:, 1], spb.simplices, hh, cmap="terrain", vmin=0, vmax=1000, shading="gouraud")
        ax.set_aspect("equal")
        ax.set_title(f"{label}, {Tm / 1e6:.0f} Myr", fontsize=10)
fig.colorbar(im, ax=axes, shrink=0.6, label="h (m)")
fig.savefig(f"{FIG_DIR}/NM6_escarpment_maps.png", dpi=120, bbox_inches="tight")
plt.close(fig)
