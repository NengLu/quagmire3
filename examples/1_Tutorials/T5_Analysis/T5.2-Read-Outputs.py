# %% [markdown]
# # T5.2. Reading model output back
#
# quagmire3 models write their fields with underworld3's `mesh.write_timestep`
# (HDF5 + XDMF). `quagmire3.analysis.ModelOutput` finds the saved steps and fields,
# rebuilds the mesh from the mesh file, reads any field onto it as a
# `MeshVariable`, and loads a step as a `quagmire3.Quagmire` surface (topography set,
# flow network rebuilt) ready for analysis.
#
# Run **T5.1** first: it writes `output_T5/`.

# %%
import os
import sys

sys.path.insert(0, "../../../src")   # the folder that holds quagmire3/

import numpy as np
import matplotlib.pyplot as plt
import underworld3 as uw
from quagmire3 import analysis, vis

fig_dir = "figures"
os.makedirs(fig_dir, exist_ok=True)

# %% [markdown]
# ## What is in the output folder

# %%
print("steps :", analysis.output_steps("range", "output_T5"))
print("fields:", analysis.output_fields("range", "output_T5"))
sorted(os.listdir("output_T5"))[:8]

# %% [markdown]
# ## `ModelOutput`
#
# The keyword arguments after `outputPath` go to `Quagmire` when a step is
# loaded. The models of T5.1 used one receiver per node (`downhill_neighbours=1`),
# so the analysis does too. The model time of each step comes from the
# `range.qixiang.json` file that `analysis.write_output` keeps.

# %%
out = analysis.ModelOutput("range", outputPath="output_T5", downhill_neighbours=1)
print(out)
print("times (Myr):", {k: round(v / 1e6, 2) for k, v in out.times.items()})
print("boundaries:", [b.name for b in out.mesh.boundaries])

# %% [markdown]
# `load(step)` returns the `Quagmire` surface of that step. The first call
# creates it; later calls reset its topography and rebuild the network, so
# the same object (and the analysis objects built on it) can step through the run.

# %%
sp = out.load(6)
print("t =", out.time(6) / 1e6, "Myr;  max height", sp.topography.array[:, 0, 0].max())
print("drainage area of the largest river (km2):", sp.upstream_area.array[:, 0, 0].max() / 1e6)

# %% [markdown]
# `read(name, step)` reads any saved field into a `MeshVariable` (one per
# name, reused). So saved fields enter sympy expressions like any other
# underworld3 variable. For example the stream-power law $E = K A^m S^n$, rebuilt
# from the saved discharge `PA` and the slope of the loaded surface, against
# the saved erosion rate `E_P`:

# %%
PA = out.read("PA", 6)
E_saved = out.read("E_P", 6)
K, m = 1.0e-5, 0.5

# the channel slope as a field: the slope towards the steepest receiver
S = uw.discretisation.MeshVariable("S_down", sp.mesh, 1, degree=1)
sp._write_variable(S, sp.downstream_slope())
E_fn = K * PA.sym[0] ** m * S.sym[0] * sp.mask.sym[0]
E_check = np.asarray(uw.function.evaluate(E_fn, sp.topography.coords)).reshape(-1)
E_fn

# %%
print("max |E(sympy) - E_P| / max E_P =",
      np.abs(E_check - E_saved.array[:, 0, 0]).max() / E_saved.array[:, 0, 0].max())

# %% [markdown]
# ## Maps through time

# %%
steps = [1, 6, 10, 16]
fig, axes = plt.subplots(1, len(steps), figsize=(16, 3.4))
for ax, i in zip(axes, steps):
    sp = out.load(i)
    vis.plot_map(sp, sp.topography, ax=ax, cmap="terrain", vmin=0, vmax=1100, scale=1e-3,
                title=f"t = {out.time(i) / 1e6:.2f} Myr", label="h (m)")
    ax.set_xlabel("x (km)")
axes[0].set_ylabel("y (km)")
plt.tight_layout()
plt.savefig(f"{fig_dir}/T5.2_maps.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## A time series from every step
#
# Mean and maximum height and the mean erosion rate. Before 3 Myr the run is at
# steady state (mean erosion = uplift = 1 mm/yr); after the uplift doubles the
# landscape grows while erosion catches up.

# %%
t, h_mean, h_max, E_mean = [], [], [], []
for i in out.steps:
    h = out.values("h", i)
    t.append(out.time(i) / 1e6)
    h_mean.append(h.mean())
    h_max.append(h.max())
    E_mean.append(out.values("E_P", i).mean() * 1e3)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].plot(t, h_mean, "o-", label="mean")
ax[0].plot(t, h_max, "s-", label="max")
ax[0].set_ylabel("height (m)")
ax[0].legend()
ax[1].plot(t, E_mean, "o-", color="tab:red")
ax[1].axhline(1.0, color="0.6", ls=":")
ax[1].axhline(2.0, color="0.6", ls=":")
ax[1].set_ylabel("mean erosion rate (mm/yr)")
for a in ax:
    a.set_xlabel("t (Myr)")
plt.tight_layout()
plt.savefig(f"{fig_dir}/T5.2_time_series.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Reading without a mesh
#
# `read_raw` returns the coordinates and values stored in one variable file
# (h5py only, no underworld3 mesh): handy for a quick look, or for other tools.

# %%
coords, values = out.read_raw("h", 16)
print(coords.shape, values.shape, values.max())

# %% [markdown]
# ## Output written without `analysis.write_output`
#
# Any `mesh.write_timestep` output can be read: the tutorials in
# `examples/1_Tutorials` write Quagmire's height as `h`. Without the
# `.qixiang.json` file the times are unknown (`out.time(i)` is `nan`), and a
# mesh whose outflow boundary is not `"Outflow"` or `"All_Boundaries"` needs
# `outflow_boundaries=[...]`, as for `Quagmire`:
#
# ```python
# out = analysis.ModelOutput("landscape", outputPath="output_ex9", outflow_boundaries=["Upper"])
# sp = out.load(out.steps[-1])
# ```
#
# **In parallel** `ModelOutput` reads on every rank (`read_timestep` maps the
# saved points onto any partition). The analysis objects of T5.3–T5.5 gather the
# network on every rank. The plots are for one process.
#
# Next: **T5.3**, river profiles, $\chi$ and $k_{sn}$.
