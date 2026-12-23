# %% [markdown]
# # T5.5. Sedimentation: where the eroded rock goes
#
# Model `foreland` of T5.1: a range uplifted at 1 mm/yr ($x < 20$ km) next to a
# basin that is not uplifted, with erosion $E = K A^m S^n$ and the deposition of
# Yuan et al. (2019), $D = G\,Q_s / Q$ with $G = 1$. Water and sediment leave
# only through the eastern edge.
#
# `quagmire3.analysis.SedimentBudget` keeps two independent records of each step:
#
# **The topography.** The surface change with the uplift taken out,
#
# $$\Delta z = z(t) - z(t_0) - U\,(t - t_0),$$
#
# is the deposit thickness where positive and the erosion depth where negative.
# Summed with the nodal areas it gives the eroded volume $V_e$ and the deposited
# volume $V_d$; $V_e - V_d$ has left the surface.
#
# **The rates** $E$ and $D$ saved by the model (`E_P`, `D_P`). The sediment flux
# leaving each node is the upstream integral
#
# $$Q_s = \int_{\mathrm{up}} (E - D)\, dA ,$$
#
# computed by `Quagmire.upstream_integral` from the sympy expression
# `E.sym[0] - D.sym[0]`. The flux it hands to the outflow nodes (the river
# mouths) is the export rate. Integrated over time, the rates should give the
# same volumes as the topography.

# %%
import os
import sys

sys.path.insert(0, "../../../src")   # the folder that holds quagmire3/

import numpy as np
import sympy
import matplotlib.pyplot as plt
from quagmire3 import analysis, vis

fig_dir = "figures"
os.makedirs(fig_dir, exist_ok=True)

out = analysis.ModelOutput("foreland", outputPath="output_T5", downhill_neighbours=1)
sp = out.load(0)
print(out)

# %% [markdown]
# ## The budget, step by step
#
# The uplift is the expression T5.1 used, rebuilt on the loaded mesh.

# %%
x, y = out.mesh.X
uplift = 0.5e-3 * (1 - sympy.tanh((x - 20.0e3) / 2.0e3)) * sp.mask.sym[0]
budget = analysis.SedimentBudget(sp, uplift=uplift)

for i in out.steps:
    out.load(i)                       # the network of this step routes Q_s
    budget.add(out.time(i), erosion_rate=out.read("E_P", i), deposition_rate=out.read("D_P", i))

budget.sediment_flux.sym, len(budget)

# %%
rates = budget.rates()
print("mass balance, max |export - (production - deposition)| / export:",
      np.max(np.abs(rates["export"] - rates["production"] + rates["deposition"]) / rates["export"]))

# %%
vol = budget.volumes()
integ = budget.integrated_rates()
km3 = 1e-9
print(f"after {vol['time'][-1] / 1e6:.1f} Myr                 eroded     deposited   exported   (km3)")
print(f"topography (net change)        {vol['eroded'][-1] * km3:8.1f}   {vol['deposited'][-1] * km3:8.1f}"
      f"   {vol['exported'][-1] * km3:8.1f}")
print(f"rates (gross, time-integrated) {integ['production'][-1] * km3:8.1f}   "
      f"{integ['deposition'][-1] * km3:8.1f}   {integ['export'][-1] * km3:8.1f}")

fill = np.loadtxt("output_T5/foreland_pit_fill.txt")
print(f"\nvolume added by pit filling in T5.1: {fill[-1] * km3:.3f} km3")

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
vis.plot_sediment_budget(budget, ax=ax[0], time_scale=1e-6, volume_scale=1e-9, time_label="t (Myr)",
                        volume_label="volume (km$^3$)")
ax[1].plot(rates["time"] / 1e6, rates["production"] * 1e-6, "o-", color="tab:red", label="production $\\sum E a$")
ax[1].plot(rates["time"] / 1e6, rates["deposition"] * 1e-6, "o-", color="tab:blue", label="deposition $\\sum D a$")
ax[1].plot(rates["time"] / 1e6, rates["export"] * 1e-6, "o-", color="k", label="export at the mouths")
ax[1].set_xlabel("t (Myr)")
ax[1].set_ylabel("rate (km$^3$/Myr)")
ax[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(f"{fig_dir}/T5.5_budget.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# **Two kinds of deposition.** The gross deposition of the rates (half of
# the production) is much larger than the deposits left in the topography. Most of $D$
# falls where $E$ is larger still, in the range: there it only slows the net
# erosion, $E - D$. Only where $D > E$, in the basin, does sediment build up.
# The net budgets agree: the time-integrated $E - D$ matches the volume the
# topography lost to within the time sampling of the saved steps (0.25 Myr) and
# the volume added by pit filling.
#
# ## Maps of erosion and deposition

# %%
dz = budget.change(-1)
E = out.read("E_P", out.steps[-1])
D = out.read("D_P", out.steps[-1])
qs = budget.records[-1]["Qs"]

fig, axes = plt.subplots(2, 2, figsize=(14, 7))
vis.plot_map(sp, sp.topography, ax=axes[0, 0], cmap="terrain", scale=1e-3, title="topography at 3 Myr",
            label="m")
thick = budget.deposit_thickness(-1)
vis.plot_map(sp, budget.nodal(np.where(thick > 0, thick, np.nan)), ax=axes[0, 1], cmap="YlGnBu",
            vmin=0, vmax=np.percentile(thick[thick > 0], 99), scale=1e-3,
            title=r"deposits, $\Delta z > 0$ (white: erosion, up to %.0f km)" % (-dz.min() / 1e3), label="m")
dmE = (D.array[:, 0, 0] - E.array[:, 0, 0]) * 1e3
lr = np.percentile(np.abs(dmE), 99)
vis.plot_map(sp, dmE, ax=axes[1, 0], cmap="RdBu", vmin=-lr, vmax=lr, scale=1e-3,
            title="$D - E$ at 3 Myr", label="mm/yr")
vis.plot_map(sp, budget.nodal(np.log10(np.maximum(qs, 1.0))), ax=axes[1, 1], cmap="viridis", scale=1e-3,
            title="sediment flux $\\log_{10} Q_s$ at 3 Myr", label="log10 m$^3$/yr")
nodes, flux = budget.outlet_fluxes(top=5)
xy = budget._gather.to_global(np.asarray(sp.coords))
axes[1, 1].plot(xy[nodes, 0] * 1e-3, xy[nodes, 1] * 1e-3, "rv", ms=7)
for a in axes.ravel():
    a.set_xlabel("x (km)")
plt.tight_layout()
plt.savefig(f"{fig_dir}/T5.5_maps.png", dpi=120, bbox_inches="tight")
plt.show()

print("the five largest river mouths (red triangles):")
for n_, f in zip(nodes, flux):
    print(f"  y = {xy[n_, 1] / 1e3:5.1f} km   Q_s = {f:9.0f} m3/yr   ({100 * f / rates['export'][-1]:.0f} % of the export)")

# %% [markdown]
# ## Deposits by basin
#
# The network of the last step splits the surface into basins (T5.4);
# `by_basin` sums the erosion and the deposits of each. The sediment delivery
# ratio, the fraction of the eroded volume that leaves the basin, is
# $1 - V_d/V_e$.

# %%
net = analysis.RiverNetwork(sp, area_threshold=1.0e6)
ids, eroded, deposited = budget.by_basin(net.basin_values)
big = np.argsort(-eroded)[:6]
print("basin   eroded (km3)   deposited (km3)   delivery ratio")
for k in big:
    print(f"{ids[k]:5d}   {eroded[k] * km3:12.2f}   {deposited[k] * km3:15.2f}   {1 - deposited[k] / eroded[k]:14.2f}")

# %%
dep = budget.depocentre(threshold=1.0, xy=xy)
print(f"deposits thicker than 1 m: {dep['area'] / 1e6:.0f} km2, {dep['volume'] * km3:.2f} km3, "
      f"up to {dep['max_thickness']:.0f} m thick, centred at x = {dep['centroid'][0] / 1e3:.1f} km, "
      f"y = {dep['centroid'][1] / 1e3:.1f} km")

# %% [markdown]
# ## Deposit thickness through time
#
# A cross-section along the basin ($y = 10$ km) shows the fans growing at the
# range front.

# %%
row = np.abs(xy[:, 1] - 10.0e3) < 300.0
order = np.argsort(xy[row, 0])
fig, ax = plt.subplots(figsize=(10, 3.5))
for k in range(2, len(budget), 2):
    h = budget.deposit_thickness(k)[row][order]
    ax.plot(xy[row, 0][order] * 1e-3, h, label=f"{budget.times[k] / 1e6:.1f} Myr")
ax.axvline(20.0, color="0.6", ls=":", label="range front")
ax.set_xlabel("x (km)")
ax.set_ylabel("deposit thickness (m)")
ax.legend(fontsize=8, ncol=2)
plt.tight_layout()
plt.savefig(f"{fig_dir}/T5.5_section.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# **Notes.**
#
# - The uplift must be the model's for $\Delta z$ to be erosion and
#   deposition. A rate that changes in time needs one budget per period.
# - Volumes are of rock, with no porosity or compaction.
# - Without saved rates (`erosion_rate=None`), only the topographic budget is kept.
# - Pit filling during the run adds volume that no rate accounts for. T5.1
#   records it so it can be compared.
