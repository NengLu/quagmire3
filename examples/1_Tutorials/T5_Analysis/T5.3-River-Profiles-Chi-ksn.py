# %% [markdown]
# # T5.3. River profiles, $\chi$ and $k_{sn}$
#
# `quagmire3.analysis.RiverNetwork` takes the steepest-descent tree of a `Quagmire`
# surface and computes, on every node:
#
# | Quantity | Definition |
# |---|---|
# | flow distance $L$ | distance to the outlet along the receivers |
# | $\chi$ | $\displaystyle\int_{x_b}^{x} \left(\frac{A_0}{A}\right)^{\theta_{\mathrm{ref}}} dx'$, integrated up from the outlet $x_b$ |
# | $k_{sn}$ (local) | $S A^{\theta_{\mathrm{ref}}}$, slope towards the receiver times area |
# | $k_{sn}$ (regression) | $A_0^{\theta_{\mathrm{ref}}}\, dz/d\chi$, least squares over $2\,$`npoints`$+1$ channel nodes |
# | Strahler order | on the channels ($A \ge A_c$) |
#
# Channel heads, confluences, outlets, trunks and tributaries come from the
# same tree. The definitions are sympy expressions of the surface fields, and
# $\theta_{\mathrm{ref}}$ and $A_0$ are `uw.expression` parameters.
#
# **What to expect.** Model `range` of T5.1 is at steady state at 3 Myr with
# $U = 1$ mm/yr, $K = 10^{-5}$, $m = 0.5$, $n = 1$. Every channel then obeys
# $S = k_s A^{-\theta}$ with $k_s = U/K = 100$ m and $\theta = 0.5$, so with
# $\theta_{\mathrm{ref}} = 0.5$ and $A_0 = 1$ m²:
#
# - both $k_{sn}$ are 100 m everywhere;
# - $z = z_b + k_{sn}\,\chi$: every river of a basin falls on one straight line in a $\chi$ plot.
#
# After 3 Myr the uplift doubles and a knickpoint (a step in $k_{sn}$ from
# 100 to 200 m) runs up every river.

# %%
import os
import sys

sys.path.insert(0, "../../../src")   # the folder that holds quagmire3/

import numpy as np
import matplotlib.pyplot as plt
from quagmire3 import analysis, vis

fig_dir = "figures"
os.makedirs(fig_dir, exist_ok=True)
U, K = 1.0e-3, 1.0e-5
ks = U / K

out = analysis.ModelOutput("range", outputPath="output_T5", downhill_neighbours=1)
sp = out.load(6)
print("t =", out.time(6) / 1e6, "Myr")

# %% [markdown]
# ## The network
#
# Channels start where the drainage area reaches $A_c = 1$ km² (four mesh cells
# across a valley here).

# %%
net = analysis.RiverNetwork(sp, area_threshold=1.0e6, theta_ref=0.5, reference_area=1.0, npoints=5)
print(f"{net.is_channel.sum()} channel nodes, {net.heads().size} heads, {net.confluences().size} confluences, "
      f"{net.outlets().size} outlets, highest Strahler order {net.order.max()}")
net.ksn_local_fn

# %%
net.dchi_dx_fn

# %% [markdown]
# ## Steady state: $\chi$ and $k_{sn}$ maps

# %%
fig, axes = plt.subplots(1, 3, figsize=(17, 4))
vis.plot_chi_map(net, ax=axes[0], scale=1e-3, title=r"$\chi$")
vis.plot_ksn_map(net, kind="local", ax=axes[1], vmin=90, vmax=110, scale=1e-3, title=r"$k_{sn} = S A^{\theta}$")
vis.plot_ksn_map(net, ax=axes[2], vmin=90, vmax=110, scale=1e-3, title=r"$k_{sn} = dz/d\chi$")
for a in axes:
    a.set_xlabel("x (km)")
plt.tight_layout()
plt.savefig(f"{fig_dir}/T5.3_steady_maps.png", dpi=120, bbox_inches="tight")
plt.show()

# %%
channel = net.is_channel & ~net.outflow
sa = net.slope_area()
thetas, r2, best = net.theta_sensitivity(basin=0)
trunk = net.trunk(0)
ksn_trunk, r2_trunk = trunk.fit_ksn()
print(f"analytic                     k_s = {ks:.1f} m, theta = 0.500")
print(f"k_sn local, median           {np.median(net.ksn_local_values[channel]):.2f} m")
print(f"k_sn regression, median      {np.nanmedian(net.ksn_values[channel]):.2f} m")
print(f"trunk z(chi) fit             {ksn_trunk:.2f} m (R2 = {r2_trunk:.6f})")
print(f"slope-area fit               k_s = {sa['ks']:.2f} m, theta = {sa['theta']:.4f}")
print(f"best theta_ref (basin 0)     {best:.2f} (R2 = {r2.max():.7f})")

# %% [markdown]
# All five estimates recover the analytic steady state, the node-by-node ones
# to round-off. The fits over a whole channel or basin are within 0.5 %: they
# include the few nodes next to the outlets and heads, where the regression
# window is cut short.

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
vis.plot_chi_profiles(net, basin=0, ax=axes[0])
axes[0].set_title("basin 0: every channel against $\\chi$")
vis.plot_slope_area(net, ax=axes[1])
axes[1].set_title("slope–area, all channels")
vis.plot_theta_sensitivity(thetas, r2, ax=axes[2])
axes[2].set_title("collinearity of $z(\\chi)$, basin 0")
plt.tight_layout()
plt.savefig(f"{fig_dir}/T5.3_steady_chi.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Long profiles
#
# `net.trunk(b)` is the longest channel of basin `b`; `net.streams(b)` lists
# the trunk and then each tributary from its head to the channel it joins.
# `net.channel(head, mouth)` takes nodes or (x, y) points (snapped to the
# nearest channel node).

# %%
streams = net.streams(basin=0)
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
vis.plot_profiles(streams[1:], ax=ax[0], color="0.6", scale=1e-3, lw=0.7)
vis.plot_profiles(streams[0], ax=ax[0], color="k", scale=1e-3, lw=1.5, label="trunk")
ax[0].set_xlabel("flow distance to outlet (km)")
ax[0].legend()
vis.plot_channels(net, ax=ax[1], scale=1e-3, background=True)
for s in streams:
    ax[1].plot(s.xy[:, 0] * 1e-3, s.xy[:, 1] * 1e-3, color="k", lw=0.8)
ax[1].plot(trunk.xy[:, 0] * 1e-3, trunk.xy[:, 1] * 1e-3, color="r", lw=2)
ax[1].set_title("basin 0, trunk in red")
plt.tight_layout()
plt.savefig(f"{fig_dir}/T5.3_profiles.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## A transient landscape: the knickpoint
#
# The same network object steps through the run: load a step, then
# `net.update()`. Colouring the trunk by its regression $k_{sn}$ shows the
# step from 100 m (upstream, still adjusted to the old uplift) to 200 m
# (downstream, adjusted to the new one).

# %%
steps = [6, 7, 8, 9, 10, 12]
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
knick = []
for i in steps:
    out.load(i)
    net.update()
    tr = net.trunk(0)
    axes[0].plot(tr.chi, tr.z, lw=1, label=f"{out.time(i) / 1e6:.2f} Myr")
    if i in (7, 9, 12):              # three profiles, so the colours do not overlap
        sc = axes[1].scatter(tr.distance * 1e-3, tr.z, c=tr.ksn, cmap="RdYlBu_r", vmin=90, vmax=210, s=10)
        axes[1].plot(tr.distance * 1e-3, tr.z, color="0.7", lw=0.7, zorder=0)
        axes[1].annotate(f"{out.time(i) / 1e6:.2f} Myr", (tr.distance[0] * 1e-3, tr.z[0]), fontsize=8,
                         xytext=(-55, 0), textcoords="offset points")
    # knickpoint: where k_sn on the trunk crosses the mean of the two steady values
    above = np.flatnonzero(tr.ksn < 150)
    knick.append((out.time(i), tr.distance[above[-1]] if above.size and i > 6 else np.nan,
                  tr.area[above[-1]] if above.size and i > 6 else np.nan))
axes[0].set_xlabel(r"$\chi$ (m)")
axes[0].set_ylabel("elevation (m)")
axes[0].legend(fontsize=8)
axes[1].set_xlabel("flow distance to outlet (km)")
axes[1].set_ylabel("elevation (m)")
plt.colorbar(sc, ax=axes[1], label=r"$k_{sn}$ (m)")
axes[0].set_title("trunk of basin 0 in $\\chi$: two straight segments")
axes[1].set_title("3.05, 3.15 and 3.30 Myr, coloured by regression $k_{sn}$")
plt.tight_layout()
plt.savefig(f"{fig_dir}/T5.3_knickpoint.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# **How fast does the knickpoint move?** For $n = 1$ a knickpoint travels up
# a river at $c = K A^m$ (Whipple & Tucker 1999), so it takes the same time,
# $\chi / (K A_0^m)$, to reach every point of equal $\chi$:
#
# $$\chi_{\mathrm{knick}}(t) = K A_0^{m} (t - t_0) .$$
#
# With $K = 10^{-5}$, $A_0 = 1$ and $t - t_0 = 50$ kyr, $\chi$ moves by 0.5 m per
# 50 kyr. The $\chi$ of the knickpoint on the trunk:

# %%
for (t, L, A), i in zip(knick[1:], steps[1:]):
    out.load(i)
    net.update()
    tr = net.trunk(0)
    j = np.argmin(np.abs(tr.distance - L))
    print(f"t - 3 Myr = {(t - 3e6) / 1e3:5.0f} kyr: knickpoint at {L / 1e3:5.1f} km from the outlet, "
          f"chi = {tr.chi[j]:.2f} m (expected {K * (t - 3.0e6):.2f} m)")

# %% [markdown]
# The knickpoint sits at the expected $\chi$ to within the window of the
# regression (5 nodes, about 2.5 km). On every river it is at the same $\chi$,
# which is why the $\chi$ map is the natural map of a transient signal:

# %%
out.load(9)
net.update()
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
vis.plot_ksn_map(net, ax=axes[0], vmin=90, vmax=210, scale=1e-3,
                title=f"$k_{{sn}}$ at {out.time(9) / 1e6:.2f} Myr")
front = net.is_channel & (np.abs(net.chi_values - K * (out.time(9) - 3.0e6)) < 0.1)
axes[0].plot(net.xy[front, 0] * 1e-3, net.xy[front, 1] * 1e-3, "k+", ms=6, label=r"$\chi = K (t - t_0)$")
axes[0].legend(loc="lower left", fontsize=8)
thetas, r2_t, best_t = net.theta_sensitivity(basin=0)
vis.plot_theta_sensitivity(thetas, r2_t, ax=axes[1])
axes[1].set_title("transient: $z(\\chi)$ is no longer one line")
plt.tight_layout()
plt.savefig(f"{fig_dir}/T5.3_transient_maps.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# In a transient landscape the best "concavity" of a basin is biased: a
# single straight line through two segments of $z(\chi)$ fits better with
# $\theta_{\mathrm{ref}} \neq m/n$. Collinearity tests should be run on parts
# of the network that share one $k_{sn}$.
#
# ## Changing $\theta_{\mathrm{ref}}$
#
# `theta_ref` is a `uw.expression`: set its value and update. `chi_for(theta)`
# returns $\chi$ for another value without changing the fields.

# %%
net.theta_ref.sym = 0.45
net.update()
print("theta_ref =", net.theta_value, "; max chi =", net.chi_values.max())
net.theta_ref.sym = 0.5
net.update();

# %% [markdown]
# The results are also underworld3 fields (`net.chi`, `net.ksn`,
# `net.ksn_local`, `net.flow_distance`, `net.strahler`, `net.channel_mask`,
# `net.basin`), so they can be written with `mesh.write_timestep` for ParaView or
# used in further sympy expressions.
#
# Next: **T5.4**, basin analysis.
