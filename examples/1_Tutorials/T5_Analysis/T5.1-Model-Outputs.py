# %% [markdown]
# # T5.1. Two landscape models to analyse
#
# The tutorials T5.2–T5.5 analyse the output of quagmire3 models with the
# `quagmire3.analysis` tools. This notebook makes that output: two small
# landscape-evolution runs with `quagmire3.ErosionDepositionPrecipitation`, written
# step by step with `qixiang.write_output`. It takes about 3 minutes on one process.
#
# **Model 1, `range`: a block uplifted against stream power** (as in C2).
#
# $$\partial_t h = U - K A^m S^n, \qquad m = 0.5,\; n = 1,\; K = 10^{-5}\ \mathrm{m^{0}\,yr^{-1}},$$
#
# on a 40 × 30 km block with all four edges at base level. The uplift is
# $U = 1$ mm/yr until 3 Myr, when the landscape is at steady state, and
# $2$ mm/yr after. At steady state every channel has
#
# $$S = k_s A^{-\theta}, \qquad k_s = \frac{U}{K} = 100\ \mathrm{m},\; \theta = m/n = 0.5,$$
#
# and after 3 Myr a wave of steepening (a knickpoint) runs up every river, with
# $k_s = 200$ m below it. Steps are saved every 0.5 Myr to 3 Myr, then every 50 kyr.
#
# **Model 2, `foreland`: a range shedding sediment into a basin.** A 40 × 20 km
# surface uplifted at 1 mm/yr in its western half only, with sediment
# deposition (Yuan et al. 2019, $G = 1$) and water leaving only through the
# eastern edge. Rivers erode the range and build fans in the basin. Steps are
# saved every 250 kyr to 3 Myr.
#
# Both start from 1 m of random noise. Pits are swamp-filled after each step
# (quagmire3 has no sink resolver inside its erosion models); the volume added by
# filling is recorded, because the sediment budget of T5.5 should count it.

# %%
import os
import sys
import time

sys.path.insert(0, "../../../src")   # the folder that holds quagmire3/

import numpy as np
import sympy
import matplotlib.pyplot as plt
import underworld3 as uw
from quagmire3 import DelaunayMesh, Quagmire, ErosionDepositionPrecipitation, plot_fields
from quagmire3 import analysis

output_path = "output_T5"
fig_dir = "figures"
if uw.mpi.rank == 0:
    os.makedirs(output_path, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

# %% [markdown]
# ## Meshes
#
# A raster of points 500 m apart, jittered by up to 20 % of the spacing inside
# so that the Delaunay triangles are irregular, then meshed with
# `quagmire3.DelaunayMesh`. The nodes flagged `on_boundary` form the
# `"Outflow"` boundary, which `Quagmire` uses as base level.

# %%
def point_mesh(Lx, Ly, dx, outflow, seed=1):
    """A jittered raster mesh; ``outflow(x, y, edge)`` flags the outflow nodes."""
    X, Y = np.meshgrid(np.arange(int(round(Lx / dx)) + 1) * dx, np.arange(int(round(Ly / dx)) + 1) * dx)
    x, y = X.ravel(), Y.ravel()
    edge = (x < 1) | (y < 1) | (x > Lx - 1) | (y > Ly - 1)
    rng = np.random.default_rng(seed)
    x = x + np.where(edge, 0.0, rng.uniform(-0.2, 0.2, x.size) * dx)
    y = y + np.where(edge, 0.0, rng.uniform(-0.2, 0.2, y.size) * dx)
    on_boundary = outflow(x, y, edge)
    mesh = DelaunayMesh(x, y, on_boundary=on_boundary, boundary_name="Outflow")
    return mesh


def noise(sp, seed=2):
    """1 m of random noise inside, 0 on the outflow nodes (a hash of the coordinates: any rank count)."""
    xy = np.asarray(sp.topography.coords)
    r = np.mod(np.sin(12.9898 * xy[:, 0] / 500 + 78.233 * xy[:, 1] / 500 + seed) * 43758.5453, 1.0)
    return r * sp.mask.array[:, 0, 0]


def fill_pits(sp, passes=50):
    """Swamp-fill closed depressions; returns the volume added (summed over ranks)."""
    before = sp._graph_values(sp.topography)
    for _ in range(passes):
        if sp.identify_global_low_points(ref_height=-1.0e300) == 0:
            break
        sp.low_points_swamp_fill(ref_height=-1.0e300)
    added = (sp._graph_values(sp.topography) - before) * sp.area
    local = float(added[sp._owned].sum())
    return uw.mpi.comm.allreduce(local) if uw.mpi.size > 1 else local

# %% [markdown]
# ## Model 1: `range`

# %%
U1, K, m, n = 1.0e-3, 1.0e-5, 0.5, 1.0
mesh1 = point_mesh(40.0e3, 30.0e3, 500.0, lambda x, y, edge: edge)
sp1 = Quagmire(mesh1, downhill_neighbours=1)
sp1.set_topography(noise(sp1))
fill_pits(sp1)

uplift = uw.expression(r"U", U1, "rock uplift rate")
ed1 = ErosionDepositionPrecipitation(sp1, precipitation=1.0, m=m, n=n, d=0.0, erodibility=K,
                                     uplift=uplift * sp1.mask.sym[0])
fields1 = [ed1.erosion_rate, ed1.deposition_rate, ed1.discharge, ed1.sediment_flux]
uw.pprint(f"range: {sp1.topography.coords.shape[0]} nodes")

# %%
save_times = list(np.arange(0.0, 3.0e6 + 1, 0.5e6)) + list(3.0e6 + np.arange(1, 11) * 0.05e6)
filled, index, t0 = 0.0, 0, time.perf_counter()
ed1.update_rates()
for t_save in save_times:
    while ed1.time < t_save - 1.0:
        uplift.sym = 2.0 * U1 if ed1.time >= 3.0e6 - 1.0 else U1
        dt = min(0.5 * ed1.estimate_dt(), t_save - ed1.time)
        ed1.solve(timestep=dt)
        filled += fill_pits(sp1)
    ed1.update_rates()
    analysis.write_output(sp1, "range", index, time=ed1.time, fields=fields1, outputPath=output_path)
    h = sp1.topography.array[:, 0, 0]
    uw.pprint(f"step {index:2d}  t = {ed1.time / 1e6:5.2f} Myr  max h {h.max():6.1f} m  "
              f"mean h {h.mean():6.1f} m  filled {filled:.3g} m3  ({time.perf_counter() - t0:.0f} s)")
    index += 1

# %% [markdown]
# ## Model 2: `foreland`
#
# Uplift $U(x) = \tfrac12 U_0 \left[1 - \tanh\left((x - 20\ \mathrm{km})/2\ \mathrm{km}\right)\right]$:
# 1 mm/yr in the range, 0 in the basin. Water and sediment leave only through
# the eastern edge ($x = 40$ km); the other edges are closed.

# %%
mesh2 = point_mesh(40.0e3, 20.0e3, 500.0, lambda x, y, edge: x > 40.0e3 - 1.0)
sp2 = Quagmire(mesh2, downhill_neighbours=1)
x2, y2 = mesh2.X
uplift2 = 0.5e-3 * (1 - sympy.tanh((x2 - 20.0e3) / 2.0e3)) * sp2.mask.sym[0]
# a gentle eastward tilt of the basin (1 m/km) so it drains to the outflow edge
sp2.set_topography(noise(sp2) + 1.0e-3 * (40.0e3 - np.asarray(sp2.topography.coords)[:, 0]) * sp2.mask.array[:, 0, 0])
fill_pits(sp2)

ed2 = ErosionDepositionPrecipitation(sp2, precipitation=1.0, m=m, n=n, d=0.0, erodibility=K, G=1.0,
                                     uplift=uplift2)
fields2 = [ed2.erosion_rate, ed2.deposition_rate, ed2.discharge, ed2.sediment_flux]

# %%
filled2 = [0.0]
index, t0 = 0, time.perf_counter()
ed2.update_rates()
for t_save in np.arange(0.0, 3.0e6 + 1, 0.25e6):
    added = 0.0
    while ed2.time < t_save - 1.0:
        dt = min(0.5 * ed2.estimate_dt(), t_save - ed2.time)
        ed2.solve(timestep=dt)
        added += fill_pits(sp2)
    if index > 0:
        filled2.append(filled2[-1] + added)
    ed2.update_rates()
    analysis.write_output(sp2, "foreland", index, time=ed2.time, fields=fields2, outputPath=output_path)
    h = sp2.topography.array[:, 0, 0]
    uw.pprint(f"step {index:2d}  t = {ed2.time / 1e6:5.2f} Myr  max h {h.max():6.1f} m  "
              f"out {ed2.sediment_to_outflow():.3g} m3/yr  filled {filled2[-1]:.3g} m3  "
              f"({time.perf_counter() - t0:.0f} s)")
    index += 1

if uw.mpi.rank == 0:
    np.savetxt(os.path.join(output_path, "foreland_pit_fill.txt"), np.array(filled2),
               header="cumulative volume added by pit filling at each saved step (m3)")

# %% [markdown]
# ## The final surfaces

# %%
fig, axes = plot_fields(sp1, {"range, 3.5 Myr": sp1.topography,
                              "erosion rate (m/yr)": ed1.erosion_rate},
                        cmap={"range, 3.5 Myr": "terrain", "erosion rate (m/yr)": "YlOrBr"})
plt.savefig(f"{fig_dir}/T5.1_range.png", dpi=120, bbox_inches="tight")
plt.show()

dz = (ed2.deposition_rate.array[:, 0, 0] - ed2.erosion_rate.array[:, 0, 0])
lim = np.percentile(np.abs(dz), 99)
fig, axes = plot_fields(sp2, {"foreland, 3 Myr": sp2.topography, "D - E (m/yr)": dz},
                        cmap={"foreland, 3 Myr": "terrain", "D - E (m/yr)": "RdBu"},
                        vmin={"D - E (m/yr)": -lim}, vmax={"D - E (m/yr)": lim})
plt.savefig(f"{fig_dir}/T5.1_foreland.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# The files are in `output_T5/`:
#
# | File | What |
# |---|---|
# | `range.mesh.00000.h5`, `foreland.mesh.00000.h5` | the meshes (with the `Outflow` boundary) |
# | `<model>.mesh.<field>.<step>.h5` | one file per field and step: `h`, `E_P`, `D_P`, `PA`, `Q_s` |
# | `<model>.mesh.<step>.xdmf` | for ParaView |
# | `<model>.qixiang.json` | the model time of each step |
# | `foreland_pit_fill.txt` | volume added by pit filling up to each step |
#
# Next: **T5.2** reads them back.
