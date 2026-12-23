# %% [markdown]
# # T5.4. Drainage basins
#
# A basin is every node that drains to one outlet. `quagmire3.analysis.Basins`
# measures each basin of a `RiverNetwork`:
#
# | Metric | Definition |
# |---|---|
# | area | $\sum a_i$ (nodal areas) |
# | relief | $z_{\max} - z_{\mathrm{outlet}}$ |
# | hypsometric integral $HI$ | $(\bar z - z_{\min}) / (z_{\max} - z_{\min})$, area-weighted (Strahler 1952) |
# | hypsometric skewness, kurtosis | of the hypsometric density (Harlin 1978) |
# | mean slope | area-weighted $\lvert\nabla h\rvert$ |
# | mean $k_{sn}$ | of the channel nodes |
# | drainage density | channel length / area |
# | elongation ratio | $2\sqrt{\mathrm{area}/\pi} / L_{\max}$ (Schumm 1956) |
# | max order | highest Strahler order |
#
# The hypsometric curve, the fraction of the basin area above each relative
# height, is a classic index of how far erosion has worked into an uplifted
# block. Here we follow it through the uplift change of model `range` and
# compare the range and the foreland of T5.1.

# %%
import os
import sys

sys.path.insert(0, "../../../src")   # the folder that holds quagmire3/

import numpy as np
import matplotlib.pyplot as plt
from quagmire3 import analysis, vis

fig_dir = "figures"
os.makedirs(fig_dir, exist_ok=True)

out = analysis.ModelOutput("range", outputPath="output_T5", downhill_neighbours=1)
sp = out.load(6)
net = analysis.RiverNetwork(sp, area_threshold=1.0e6, theta_ref=0.5)

# %% [markdown]
# ## The basins at steady state (3 Myr)
#
# Basins are numbered by size (0 is the largest). `Basins(net)` keeps every
# basin with a channel; `largest=` keeps the biggest few.

# %%
basins = analysis.Basins(net, largest=10)
print(basins.summary(scale={"area": 1e-6, "drainage_density": 1e3}))
print("(area in km2, drainage density in km/km2)")

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1.4, 1]})
vis.plot_basins(basins, ax=axes[0], scale=1e-3)
axes[0].set_title("the 10 largest basins and their outlets")
axes[0].set_xlabel("x (km)")
vis.plot_hypsometry(basins, ids=basins.ids[:6], ax=axes[1])
axes[1].set_title("hypsometric curves")
plt.tight_layout()
plt.savefig(f"{fig_dir}/T5.4_basins.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# At steady state the basins look alike: mean $k_{sn}$ is 100 m everywhere
# (T5.3) and $HI \approx 0.5$. Relief grows with basin size, because a longer trunk
# has a larger $\chi$ at its head and $z_{\mathrm{head}} = k_{sn}\,\chi_{\mathrm{head}}$:

# %%
all_basins = analysis.Basins(net)          # every basin with a channel
t = all_basins.table
chi_head = np.array([net.chi_values[net.trunk(b).nodes[0]] for b in all_basins.ids])

fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
axes[0].loglog(t["area"] / 1e6, t["relief"], "o", ms=3)
axes[0].set_xlabel("basin area (km$^2$)")
axes[0].set_ylabel("relief (m)")
axes[1].plot(chi_head, t["relief"], "o", ms=3)
axes[1].plot([0, chi_head.max()], [0, 100 * chi_head.max()], "r-", label=r"$z = k_{sn}\chi$, $k_{sn}$ = 100 m")
axes[1].set_xlabel(r"$\chi$ of the trunk head (m)")
axes[1].set_ylabel("relief (m)")
axes[1].legend(fontsize=8)
axes[2].semilogx(t["area"] / 1e6, t["hypsometric_integral"], "o", ms=3)
axes[2].set_xlabel("basin area (km$^2$)")
axes[2].set_ylabel("HI")
plt.tight_layout()
plt.savefig(f"{fig_dir}/T5.4_scaling.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# The relief is $k_{sn}\,\chi$ at the trunk head plus the hillslope above it
# (the red line is a lower bound). The relief of the smallest basins is mostly
# hillslope.
#
# ## The same basins through the uplift change
#
# To follow a basin through time, follow its outlet node: the outlets are
# fixed boundary nodes, and `net.basin_of(node)` gives the label of the basin
# that drains to it at each step.

# %%
outlets = [int(net.basin_sinks[b]) for b in basins.ids[:4]]
history = {o: [] for o in outlets}
times = []
for i in out.steps[6:]:
    out.load(i)
    net.update()
    b_now = analysis.Basins(net)
    times.append(out.time(i) / 1e6)
    for o in outlets:
        k = int(np.flatnonzero(b_now.ids == net.basin_of(o))[0])
        history[o].append((b_now.table["hypsometric_integral"][k], b_now.table["relief"][k],
                           b_now.table["mean_ksn"][k]))

fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
for n, o in enumerate(outlets):
    h = np.array(history[o])
    for j in range(3):
        axes[j].plot(times, h[:, j], "o-", ms=3, label=f"basin {basins.ids[n]}")
for a, label in zip(axes, ["HI", "relief (m)", r"mean channel $k_{sn}$ (m)"]):
    a.set_xlabel("t (Myr)")
    a.set_ylabel(label)
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.savefig(f"{fig_dir}/T5.4_history.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# After the uplift doubles, the knickpoint steepens the lower rivers while
# the uplands are carried up unchanged:
#
# - **Mean $k_{sn}$** climbs from 100 m to 200 m as the knickpoint sweeps
#   through. It gets there first in the smallest basin (3): the knickpoint
#   moves at a constant rate in $\chi$, $K A_0^m$ (T5.3), so it reaches the heads
#   of the basins with the smallest $\chi$ first.
# - **HI** rises while the steepened lower reaches lift the middle of the
#   basin, then falls back towards 0.5 as the knickpoint reaches the heads. The
#   new steady state is the old one stretched by 2 in height, with the same
#   hypsometry.
# - **Relief** grows at nearly the full extra uplift, 1 mm/yr, until the
#   knickpoint reaches the divides.
#
# ## Range and foreland
#
# Model `foreland` of T5.1 drains everything to its eastern edge. Its basins
# start in the range and cross the basin, where the rivers deposit sediment.
# The hypsometric curves show this: most of the area is low.

# %%
fo = analysis.ModelOutput("foreland", outputPath="output_T5", downhill_neighbours=1)
sp_f = fo.load(fo.steps[-1])
net_f = analysis.RiverNetwork(sp_f, area_threshold=1.0e6, theta_ref=0.5)
basins_f = analysis.Basins(net_f, largest=6)
print(basins_f.summary(scale={"area": 1e-6, "drainage_density": 1e3}))

fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
vis.plot_basins(basins_f, ax=axes[0], scale=1e-3)
axes[0].set_title(f"foreland at {fo.time(fo.steps[-1]) / 1e6:.0f} Myr: the 6 largest basins")
vis.plot_hypsometry(basins_f, ax=axes[1])
plt.tight_layout()
plt.savefig(f"{fig_dir}/T5.4_foreland.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# The table is a dict of arrays (`basins.table`) or, with pandas,
# `basins.to_dataframe()`.
#
# Next: **T5.5**, sedimentation.
