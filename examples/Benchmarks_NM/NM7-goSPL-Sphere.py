# %% [markdown]
# # NM7: quagmire3 against goSPL on a sphere
#
# goSPL's main use is global landscape evolution on a spherical mesh; quagmire3 runs on
# any underworld3 surface, including `SphericalManifold`. This case runs both on
# **the same spherical triangles**, with the same continents, uplift and erosion law.
#
# **Set-up.**
#
# - **Planet:** Earth radius $R$ = 6371 km; `SphericalManifold(cellSize=0.035)`,
#   12,339 nodes, ~220 km spacing. goSPL reads the same triangles with the
#   coordinates multiplied by $R$ (`npdata`; a closed mesh, so goSPL runs in
#   global mode with no domain edges).
# - **Continents:** two spherical caps (35° and 22° in radius) start 1–2 m above
#   sea level, with 1 m of random noise. The ocean floor is at −1 m. Sea level 0
#   is the only base level: rivers end at the coast.
# - **Forcing:** uplift $U$ = 1 mm/yr on the continents, none in the ocean; uniform
#   rain 1 m/yr; stream power $E = K A^m S$ with $K = 5\times10^{-6}$, $m = 0.5$,
#   $n = 1$; no deposition, no hillslope diffusion, no marine sedimentation
#   (goSPL `nodep: True`, `seadepo: False`); 10 Myr (steady after ~2 Myr).
# - **quagmire3:** single-flow routing (`downhill_neighbours=1`), `base_level=0`,
#   explicit `ErosionDepositionPrecipitation`, land pits swamp-filled after each
#   step (only above sea level, the ocean is never filled).
# - **goSPL:** `flowdir: 1`, implicit SPL, priority-flood depressions, Δt = 20 kyr.
#
# **Units in quagmire3.** The quagmire3 sphere has radius 1. With $m = 0.5$ the erosion law
# is unchanged if heights and uplift are also divided by $R$: $h' = h/R$,
# $U' = U/R$, $A' = A/R^2$, so $K A'^{1/2} S = E/R$ with the same $K$, and the
# time is in years in both codes. Results are converted back to metres.
#
# **Measures.**
#
# 1. **Routing on the sphere:** goSPL's final discharge against quagmire3's drainage
#    area on the same surface, and the water balance at the coast.
# 2. **Steady-state law** $K A^m S / U = 1$ node by node on the land channels.
# 3. **Relief and hypsometry** of each continent, and the approach to steady state.
# 4. **Cost**, with goSPL's phase profile.

# %%
import os
import glob
import time

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import underworld3 as uw

from nm_utils import Timer, print_table, FIG_DIR, HERE
from quagmire3 import Quagmire, ErosionDepositionPrecipitation
from gospl.model import Model as GosplModel

def _patch_gospl_pitgraph():
    """Work around a goSPL 2026.7 bug in global (closed-mesh) runs with several landmasses.

    `_fillFromEdges` sizes its label array from the largest *target* label only
    (`cgraph[:, 1].max()`), but on a sphere two continents give spill edges 1 -> 0 and
    2 -> 0, so source label 2 is out of range (IndexError). The fix sizes it from both
    columns. Applied only when the buggy line is present.
    """
    import inspect
    import textwrap
    import gospl.flow.pitfilling as pf
    cls = next(c for c in vars(pf).values() if isinstance(c, type) and "_fillFromEdges" in vars(c))
    src = textwrap.dedent(inspect.getsource(cls._fillFromEdges))
    bad = "nb_global = int(cgraph[:, 1].max()) + 2"
    if bad in src:
        ns = {}
        exec(src.replace(bad, "nb_global = int(cgraph[:, :2].max()) + 2"), vars(pf), ns)
        cls._fillFromEdges = ns["_fillFromEdges"]
        print("goSPL: patched _fillFromEdges (label array sized from both edge columns)")


_patch_gospl_pitgraph()

WORK = os.path.join(HERE, "NM7_work")
os.makedirs(WORK, exist_ok=True)

R = 6371.0e3                 # m
CELL = 0.035                 # cell size on the unit sphere (~220 km)
U, K, M = 1.0e-3, 5.0e-6, 0.5
T_END = float(os.environ.get("NM7_T_END", 10.0e6))     # set NM7_T_END for a quick test
DT_G, T_OUT = 2.0e4, 2.5e5
OCEAN = -1.0                 # m

# %% [markdown]
# ## The sphere, the continents and the quagmire3 surface

# %%
mesh = uw.meshing.SphericalManifold(radius=1.0, cellSize=CELL)
sp = Quagmire(mesh, downhill_neighbours=1, base_level=0.0, neighbour_rule="slope")
xyz = np.asarray(sp.coords)
tris = np.asarray(sp.simplices)
lon = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
lat = np.degrees(np.arcsin(np.clip(xyz[:, 2], -1, 1)))


def unit(lat_deg, lon_deg):
    la, lo = np.radians(lat_deg), np.radians(lon_deg)
    return np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


CAPS = {"continent 1 (35° cap)": (unit(15.0, 20.0), 35.0), "continent 2 (22° cap)": (unit(-35.0, 140.0), 22.0)}
cont_id = np.zeros(sp.npoints, int)
for k, (c, rad) in enumerate(CAPS.values(), start=1):
    cont_id[np.degrees(np.arccos(np.clip(xyz @ c, -1, 1))) < rad] = k
land0 = cont_id > 0
noise = np.random.default_rng(11).random(sp.npoints)
h0 = np.where(land0, 1.0 + noise, OCEAN)                 # m
node_area = np.asarray(sp.area) * R**2                   # m^2 (quagmire3 nodal areas)


def fill_land_pits(sp, passes=50):
    """Swamp-fill closed depressions above sea level only (the ocean is the base level)."""
    for k in range(passes):
        if sp.identify_global_low_points(ref_height=0.0) == 0:
            return k
        sp.low_points_swamp_fill(ref_height=0.0)
    return passes


sp._set_height(h0 / R)
fill_land_pits(sp)
h0 = sp._graph_values(sp.topography).copy() * R
print(f"{sp.npoints} nodes, {len(tris)} triangles; land {land0.sum()} nodes, "
      f"{node_area[land0].sum() / 1e12:.1f}e12 m² "
      f"({100 * node_area[land0].sum() / node_area.sum():.0f} % of the sphere); "
      f"mean spacing {R * np.sqrt(4 * np.pi / sp.npoints * 2 / np.sqrt(3)) / 1e3:.0f} km")

# %% [markdown]
# ## goSPL on the same triangles

# %%
def gospl_sphere_inputs(tag, h_init, uplift, t_end=T_END, dt=DT_G):
    base = os.path.join(WORK, tag)
    np.savez(base + "_mesh.npz", v=xyz * R, c=tris, z=h_init)
    np.savez(base + "_uplift.npz", t=uplift)
    yml = base + ".yml"
    with open(yml, "w") as f:
        f.write(f"""name: {tag}
domain:
  npdata: ['{base}_mesh','v','c','z']
  flowdir: 1
  radius: {R}
  nodep: True
  seadepo: False
time:
  start: 0.
  end: {t_end}
  dt: {dt}
  tout: {T_OUT}
spl:
  K: {K}
  m: {M}
  n: 1.
  d: 0.
  G: 0.
diffusion:
  hillslopeKa: 0.
  hillslopeKm: 0.
sea:
  position: 0.
climate:
  - start: 0.
    uniform: 1.0
tectonics:
  - start: 0.
    end: {t_end}
    upsub: ['{base}_uplift','t']
output:
  dir: '{base}_out'
  makedir: False
""")
    return yml


def run_gospl(tag, t_end=T_END, dt=DT_G):
    """Run goSPL on the sphere; returns heights, discharge, snapshots (quagmire3 node order), timings and profile."""
    yml = gospl_sphere_inputs(tag, h0, np.where(land0, U, 0.0), t_end, dt)
    t0 = time.perf_counter()
    model = GosplModel(yml, verbose=False, profile=True)
    t1 = time.perf_counter()
    model.runProcesses()
    t2 = time.perf_counter()
    locIDs = np.asarray(model.locIDs).copy()
    h = np.zeros(sp.npoints)
    Q = np.zeros(sp.npoints)
    h[locIDs] = model.hLocal.getArray()
    Q[locIDs] = model.FAL.getArray()
    prof = model.profiler.reduce(total_wall=t2 - t1)
    outdir = model.outputDir
    model.destroy()
    snaps = []
    for path in sorted(glob.glob(os.path.join(outdir, "h5", "gospl.*.p0.h5")), key=lambda p: int(p.split(".")[-3])):
        with h5py.File(path, "r") as f:
            hh = np.zeros(sp.npoints)
            hh[locIDs] = f["elev"][:, 0]
            snaps.append(hh)
    run = {"setup": t1 - t0, "run": t2 - t1, "steps": int(round(t_end / dt))}
    print(f"goSPL ({tag}): {run['steps']} steps in {run['run']:.1f} s (+{run['setup']:.1f} s setup), "
          f"{len(snaps)} snapshots")
    return h, Q, snaps, run, prof


h_g, Q_g, snaps_g, gospl_run, prof = run_gospl("sphere")
# the same run with a 4x smaller step, to 4 Myr (steady after ~2 Myr): see the river-mouth discussion below
h_g5, Q_g5, _s, gospl_run5, _p = run_gospl("sphere_dt5k", t_end=4.0e6, dt=DT_G / 4)

# %% [markdown]
# ## quagmire3 (explicit)

# %%
sp._set_height(h0 / R)
ed = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=M, n=1.0, d=0.0, erodibility=K,
                                    uplift=(U / R) * sp.mask.sym[0])
timer_now, t_start = time.perf_counter, time.perf_counter()
t, steps, timer = 0.0, 0, Timer()
snaps_u, next_out = [h0.copy()], T_OUT
with timer:
    while t < T_END - 1e-6:
        # floors: min_rate in model units (h/R per yr), 1e-6 m/yr -> 1e-6/R; min_slope 1e-6, because the
        # continental rivers are gentler than the default 1e-3 floor, which would overestimate the CFL step
        dt = min(0.5 * ed.estimate_dt(min_slope=1.0e-6, min_rate=1.0e-6 / R), T_END - t, next_out - t)
        ed.solve(timestep=dt)
        fill_land_pits(sp)
        t += dt
        steps += 1
        if t >= next_out - 1e-6:
            snaps_u.append(sp._graph_values(sp.topography).copy() * R)
            next_out += T_OUT
            if abs(t / 1e6 - round(t / 1e6)) < 1e-9:
                print(f"  quagmire3 t = {t / 1e6:.0f} Myr, {steps} steps, {timer_now() - t_start:.0f} s", flush=True)
h_u = sp._graph_values(sp.topography).copy() * R
print(f"quagmire3: {steps} explicit steps in {timer.total:.1f} s")

# %% [markdown]
# ## 1. Routing on the sphere
#
# quagmire3's single-flow drainage area is computed on goSPL's final surface and
# compared with goSPL's discharge there (rain 1 m/yr, so discharge in m³/yr equals
# the drained area in m²). The node areas differ slightly (goSPL: Voronoi cells;
# quagmire3: one third of the adjacent triangles), so the comparison is a ratio.

# %%
def slope_area(h):
    """Steepest receiver slope and single-flow drainage area (m²) of surface h (m) on the quagmire3 mesh."""
    sp._set_height(h / R)
    S = sp.downstream_slope()
    A = sp._graph_values(sp.upstream_area) * R**2
    rcv = np.asarray(sp.down_neighbour[1]).copy()
    return A, S, rcv


A_on_g, S_g, rcv_g = slope_area(h_g)
land_g = h_g > 0
big = land_g & (A_on_g > 20 * np.median(node_area))
ratio_Q = Q_g[big] / A_on_g[big]
# water leaving each continent: the drained area of the land nodes whose receiver is in the sea
rows = [("goSPL discharge / quagmire3 area, rivers (A > 20 cells)", f"{np.median(ratio_Q):.4f}",
         f"{np.percentile(ratio_Q, 10):.3f} – {np.percentile(ratio_Q, 90):.3f}", int(big.sum()))]
mouth = land_g & (h_g[rcv_g] <= 0.0)
if True:
    for k, name in enumerate(CAPS, start=1):
        sel = mouth & (cont_id == k)
        rows.append((f"{name}: outflow at the coast / land area (quagmire3)",
                     f"{A_on_g[sel].sum() / node_area[land_g & (cont_id == k)].sum():.4f}", "", int(sel.sum())))
        rows.append((f"{name}: outflow at the coast / land area (goSPL)",
                     f"{Q_g[sel].sum() / node_area[land_g & (cont_id == k)].sum():.4f}", "", int(sel.sum())))
print_table(("quantity", "median / value", "10–90 %", "nodes"), rows)

# %% [markdown]
# **Routing on the sphere agrees.**
#
# - goSPL's discharge equals quagmire3's drainage area on the same surface to 0.02 %
#   in the median (10–90 %: 0.997–1.003). The spread is the difference between
#   goSPL's Voronoi node areas and quagmire3's nodal areas.
# - All the water of each continent leaves at the coast in both codes: outflow /
#   land area = 1.0000 (quagmire3) and 0.9996 / 1.0005 (goSPL) for the two continents.

# %% [markdown]
# ## 2. Steady-state law, relief and cost

# %%
A_u, S_u, rcv_u = slope_area(h_u)


def law(A, S, h, rcv):
    """K A^m S / U on the channel nodes (A > 20 cells), split into inland nodes and river mouths
    (receiver in the sea)."""
    ch = (h > 0) & (A > 20 * np.median(node_area)) & (S > 0)
    q = K * A ** M * S / U
    at_mouth = h[rcv] <= 0.0
    return q[ch & ~at_mouth], q[ch & at_mouth]


def pr(q):
    return f"{np.median(q):.4f} ({np.percentile(q, 10):.3f} – {np.percentile(q, 90):.3f})"


res = {"goSPL (implicit, 20 kyr)": (h_g, A_on_g, S_g, rcv_g, gospl_run["steps"], gospl_run["run"]),
       "quagmire3 (explicit)": (h_u, A_u, S_u, rcv_u, steps, timer.total)}
rows = []
for label, (h, A, S, rcv, n, wall) in res.items():
    q_in, q_mouth = law(A, S, h, rcv)
    row = [label, n, f"{wall:.1f}", pr(np.concatenate((q_in, q_mouth))), pr(q_in), pr(q_mouth)]
    for k in (1, 2):
        sel = (cont_id == k) & (h > 0)
        row += [f"{h[sel].max():.0f}", f"{h[sel].mean():.0f}"]
    rows.append(tuple(row))
print_table(("run", "steps", "wall (s)", "K A^m S/U: all channels, median (10–90 %)", "inland channels",
             "river mouths", "max h C1 (m)", "mean h C1 (m)", "max h C2 (m)", "mean h C2 (m)"), rows)
mouth_g = (h_g > 0) & (h_g[rcv_g] <= 0) & (A_on_g > 20 * np.median(node_area))
print(f"river mouths (A > 20 cells): {int(mouth_g.sum())}; mean height there goSPL {h_g[mouth_g].mean():.0f} m, "
      f"quagmire3 {h_u[mouth_g].mean():.0f} m")

# River mouths: the receiver is an ocean node that is never uplifted. goSPL erodes before the
# step's uplift is felt by the receiver, so at steady state c (h - h_r) = U dt (1 + c) with
# c = K A^m dt / dx: the slope there is steeper by the factor 1 + c (see the table).
# Inland the receiver is uplifted too, and the factor cancels.
c_mouth = K * A_on_g[mouth_g] ** M * DT_G / np.linalg.norm((xyz[mouth_g] - xyz[rcv_g[mouth_g]]) * R, axis=1)
q_mouth = K * A_on_g[mouth_g] ** M * S_g[mouth_g] / U
A_g5, S_g5, rcv_g5 = slope_area(h_g5)
q_in5, q_mouth5 = law(A_g5, S_g5, h_g5, rcv_g5)
rows = [("goSPL, dt = 20 kyr", f"{np.median(q_mouth):.3f}", f"{np.median(1 + c_mouth):.3f}",
         f"{h_g[mouth_g].mean():.0f}",
         f"{(h_g - h_u)[both0 := (h_g > 0) & (h_u > 0)].mean():.0f}", f"{gospl_run['run']:.1f}"),
        ("goSPL, dt = 5 kyr", f"{np.median(q_mouth5):.3f}", f"{np.median(1 + c_mouth / 4):.3f}",
         f"{h_g5[mouth_g].mean():.0f}", f"{(h_g5 - h_u)[both0].mean():.0f}", f"{gospl_run5['run']:.1f}"),
        ("quagmire3 (explicit)", "1.000", "1", f"{h_u[mouth_g].mean():.0f}", "0", f"{timer.total:.1f}")]
print_table(("run", "river mouths: median K A^m S/U", "1 + K A^m dt/dx",
             "mean mouth height (m)", "mean land height − quagmire3 (m)", "wall (s)"), rows)

# %% [markdown]
# **Steady state (10 Myr; reached after ~2 Myr in both codes).**
#
# | | inland channels: median $K A^m S/U$ (10–90 %) | river mouths | mean h, C1 / C2 | max h, C1 / C2 | steps | wall |
# |---|---|---|---|---|---|---|
# | goSPL, Δt = 20 kyr | 1.0002 (0.999–1.001) | 1.60 (1.53–2.07) | 454 / 399 m | 1107 / 983 m | 500 | 10 s |
# | quagmire3 (explicit) | 1.0000 (1.000–1.000) | 1.000 | 432 / 378 m | 1083 / 946 m | 1279 | 32 s |
#
# - **Inland the two codes agree with the law** to 0.1 %.
# - **River mouths.** The 19 large river mouths drain into ocean nodes that are
#   never uplifted. goSPL's step erodes before the receiver's uplift is felt, so at
#   steady state the slope there is steeper by $1 + c$, $c = K A^m \Delta t/\Delta x$
#   (median 1.599 measured vs 1.586 predicted). Inland the receiver is uplifted by
#   the same amount and the factor cancels.
# - **The whole continent sits on its mouths**: goSPL's mouths are 18 m higher
#   (52 vs 34 m), and the continents ~22 m higher on average (5 %).
# - **It is a time-step effect.** With Δt = 5 kyr the mouth factor falls to 1.16
#   (predicted 1.146) and the offset to 7 m. quagmire3's explicit step does not have it.

d = h_g - h_u
both = (h_g > 0) & (h_u > 0)
print(f"goSPL − quagmire3 on land: mean {d[both].mean():.0f} m, median |d| {np.median(np.abs(d[both])):.0f} m; "
      f"land nodes goSPL {int((h_g > 0).sum())}, quagmire3 {int((h_u > 0).sum())}, initial {int(land0.sum())}")

# approach to steady state: mean land height every T_OUT
times = np.arange(len(snaps_g)) * T_OUT / 1e6
mean_g = [s[land0].mean() for s in snaps_g]
mean_u = [s[land0].mean() for s in snaps_u]
for tm in (0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0):
    k = int(round(tm * 1e6 / T_OUT))
    if k < len(mean_g) and k < len(mean_u):
        print(f"t = {tm:4.1f} Myr: mean land height goSPL {mean_g[k]:.0f} m, quagmire3 {mean_u[k]:.0f} m")

if prof:
    total = prof["__meta__"]["total_wall"] if prof.get("__meta__") else None
    phase_rows = [(name, f"{v['mean']:.2f}", f"{1e3 * v['mean'] / gospl_run['steps']:.2f}",
                   f"{100 * v['mean'] / total:.0f} %" if total else "")
                  for name, v in sorted(((k, v) for k, v in prof.items() if k != "__meta__"), key=lambda kv: -kv[1]["mean"])]
    print_table(("goSPL phase (sphere; phases are nested)", "total (s)", "per step (ms)", "share"), phase_rows)

# %% [markdown]
# **Cost (serial, 12,339 nodes).** goSPL takes 500 implicit 20 kyr steps in 10 s
# (21 ms per step); quagmire3 1279 explicit steps in 32 s (25 ms per step), about 3×
# longer (229 s and 22× before the faster rebuild of 2026-11-29). goSPL's profile on the sphere is the same as on the plane (NM6): flow 68 %,
# of which the priority-flood fill is 53 % of the run; the flow KSP is 5 % and the
# implicit erosion 21 %.

# %% [markdown]
# ## Figures

# %%
def mollweide(ax, values, title, cmap="terrain", vmin=None, vmax=None, label="h (m)"):
    sc = ax.scatter(np.radians(lon), np.radians(lat), c=values, s=3, cmap=cmap, vmin=vmin, vmax=vmax, lw=0)
    ax.set_title(title, fontsize=10)
    ax.set_xticklabels([])
    ax.grid(True, lw=0.3)
    plt.colorbar(sc, ax=ax, orientation="horizontal", shrink=0.7, pad=0.05, label=label)


vmax = max(h_g.max(), h_u.max())
fig = plt.figure(figsize=(17, 10))
mollweide(fig.add_subplot(2, 3, 1, projection="mollweide"), h_g, f"goSPL, {T_END / 1e6:.0f} Myr (max {h_g.max():.0f} m)",
          vmin=-50, vmax=vmax)
mollweide(fig.add_subplot(2, 3, 2, projection="mollweide"), h_u, f"quagmire3, {T_END / 1e6:.0f} Myr (max {h_u.max():.0f} m)",
          vmin=-50, vmax=vmax)
lim = np.percentile(np.abs(d[both]), 98)
mollweide(fig.add_subplot(2, 3, 3, projection="mollweide"), np.where(both, d, np.nan),
          "goSPL − quagmire3 (land)", cmap="RdBu_r", vmin=-lim, vmax=lim, label="Δh (m)")
ax = fig.add_subplot(2, 3, 4)
AA = np.logspace(np.log10(np.median(node_area)), np.log10(node_area[land0].sum()), 50)
ax.loglog(AA, U / K * AA ** -M, "-", color="0.6", lw=3, label="S = (U/K) A^-m", zorder=1)
for (label, (h, A, S, rcv, _, _)), mk in zip(res.items(), ("o", "x")):
    ch = (h > 0) & (A > np.median(node_area)) & (S > 0)
    at_mouth = ch & (h[rcv] <= 0)
    ax.loglog(A[ch & ~at_mouth], S[ch & ~at_mouth], mk, ms=3, mfc="none", alpha=0.6, label=f"{label}, inland")
    ax.loglog(A[at_mouth], S[at_mouth], mk, ms=4, alpha=0.9, label=f"{label}, river mouths")
ax.set_xlabel("drainage area A (m²)")
ax.set_ylabel("steepest slope S")
ax.set_title(f"Slope–area at {T_END / 1e6:.0f} Myr")
ax.legend(fontsize=7)
ax = fig.add_subplot(2, 3, 5)
for (label, (h, *_r)), color in zip(res.items(), ("C0", "C1")):
    for k, ls in ((1, "-"), (2, "--")):
        sel = (cont_id == k) & (h > 0)
        order = np.argsort(h[sel])[::-1]
        frac = np.cumsum(node_area[sel][order]) / node_area[sel].sum()
        ax.plot(frac, h[sel][order], ls, color=color, label=f"{label.split(' (')[0]}, C{k}")
ax.set_xlabel("fraction of continent area above")
ax.set_ylabel("height (m)")
ax.set_title("Hypsometry per continent")
ax.legend(fontsize=7)
ax = fig.add_subplot(2, 3, 6)
ax.plot(times, mean_g, "o-", ms=3, label="goSPL")
ax.plot(np.arange(len(mean_u)) * T_OUT / 1e6, mean_u, "s--", ms=3, label="quagmire3")
ax.set_xlabel("time (Myr)")
ax.set_ylabel("mean height of the continents (m)")
ax.set_title("Approach to steady state")
ax.legend(fontsize=8)
fig.suptitle("NM7. quagmire3 and goSPL on the same spherical mesh (12,339 nodes, ~220 km)", fontsize=12)
fig.savefig(f"{FIG_DIR}/NM7_gospl_sphere.png", dpi=120, bbox_inches="tight")
plt.close(fig)
