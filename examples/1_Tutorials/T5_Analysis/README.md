# T5. Geomorphic analysis of quagmire3 models with `quagmire3.analysis`

`quagmire3.analysis` reads the output of quagmire3 models back onto their
underworld3 mesh and analyses the landscape: river profiles, $\chi$, $k_{sn}$,
drainage basins and sediment budgets. It carries the river-profile tools of
[UWG_QiXiang](https://github.com/NengLu/UWG_QiXiang) over to unstructured
underworld3 meshes, with methods from [landspy](https://github.com/geolovic/landspy)
and TopoToolbox; its figures are in `quagmire3.vis`. The results are MeshVariables, and the definitions are sympy
expressions of them, with `uw.expression` parameters.

Run the notebooks in order: T5.1 writes the model output that T5.2–T5.5 read.

| Notebook | What it shows | Run time (1 process) |
|---|---|---|
| [T5.1-Model-Outputs](T5.1-Model-Outputs.ipynb) | Two models written with `analysis.write_output`: `range` (uplift against stream power to steady state, then the uplift doubles) and `foreland` (a range shedding sediment into a basin, Yuan et al. 2019 deposition) | ~3 min |
| [T5.2-Read-Outputs](T5.2-Read-Outputs.ipynb) | `ModelOutput`: steps, fields and times; load a step as a `Quagmire`; read fields into MeshVariables and use them in sympy; time series; raw HDF5 | ~10 s |
| [T5.3-River-Profiles-Chi-ksn](T5.3-River-Profiles-Chi-ksn.ipynb) | `RiverNetwork`: $\chi$ and $k_{sn}$ maps, long profiles, $\chi$ plots, slope–area, $\theta$ sensitivity; checked against the analytic steady state; a knickpoint followed through time | ~10 s |
| [T5.4-Basin-Analysis](T5.4-Basin-Analysis.ipynb) | `Basins`: area, relief, hypsometry, drainage density, shape; scaling with size; basins followed through the uplift change; range vs foreland | ~10 s |
| [T5.5-Sedimentation](T5.5-Sedimentation.ipynb) | `SedimentBudget`: eroded, deposited and exported volumes from the topography and from the rates; mass balance; sediment flux and river mouths; deposits by basin; depocentre; deposit growth | ~10 s |

Each `.ipynb` has a matching `.py` (jupytext percent format) with the same
cells. Figures are saved to `figures/`.

## Gallery

| Example | Typical figures |
|---|---|
| **[T5.1](T5.1-Model-Outputs.ipynb)**<br>the two models: `range` and `foreland` | <img src="figures/T5.1_range.png" width="420"> <img src="figures/T5.1_foreland.png" width="420"> |
| **[T5.2](T5.2-Read-Outputs.ipynb)**<br>fields and time series read back | <img src="figures/T5.2_maps.png" width="420"> <img src="figures/T5.2_time_series.png" width="420"> |
| **[T5.3](T5.3-River-Profiles-Chi-ksn.ipynb)**<br>$k_{sn}$ maps and long profiles; a knickpoint | <img src="figures/T5.3_steady_maps.png" width="420"> <img src="figures/T5.3_profiles.png" width="420"> |
| **[T5.4](T5.4-Basin-Analysis.ipynb)**<br>basins and their hypsometry | <img src="figures/T5.4_basins.png" width="420"> <img src="figures/T5.4_foreland.png" width="420"> |
| **[T5.5](T5.5-Sedimentation.ipynb)**<br>sediment budget and deposits | <img src="figures/T5.5_budget.png" width="420"> <img src="figures/T5.5_maps.png" width="420"> |

## The tools

```python
from quagmire3 import analysis, vis

out = analysis.ModelOutput("range", outputPath="output_T5", downhill_neighbours=1)
sp = out.load(6)                                   # quagmire3.Quagmire of step 6

net = analysis.RiverNetwork(sp, area_threshold=1.0e6, theta_ref=0.5)
net.chi, net.ksn, net.ksn_local                    # MeshVariables
net.ksn_local_fn                                   # S * A**theta_ref   (sympy)
trunk = net.trunk(0)                               # Channel: xy, z, distance, area, chi, ksn
thetas, r2, best = net.theta_sensitivity(basin=0)

basins = analysis.Basins(net, largest=10)
print(basins.summary())

budget = analysis.SedimentBudget(sp, uplift=U_fn)
for i in out.steps:
    out.load(i)
    budget.add(out.time(i), erosion_rate=out.read("E_P", i), deposition_rate=out.read("D_P", i))
budget.volumes(), budget.rates()

vis.plot_chi_map(net, scale=1e-3)                  # figures: quagmire3.vis
vis.plot_chi_profiles(net, basin=0)
vis.plot_sediment_budget(budget)
```

| Module | Contents |
|---|---|
| `src/quagmire3/analysis/outputs.py` | `write_output`, `output_steps`, `output_fields`, `ModelOutput` |
| `src/quagmire3/analysis/network.py` | `RiverNetwork`, `Channel`, `tree_integral`, `tree_root` |
| `src/quagmire3/analysis/basins.py` | `Basins`, `hypsometric_curve` |
| `src/quagmire3/analysis/sediment.py` | `SedimentBudget` |
| `src/quagmire3/vis/` | `plot_map`, `plot_channels`, `plot_chi_map`, `plot_ksn_map`, `plot_profiles`, `plot_chi_profiles`, `plot_slope_area`, `plot_theta_sensitivity`, `plot_basins`, `plot_hypsometry`, `plot_sediment_budget` |

Tests: `tests/test_analysis.py` (1 or more ranks).

## How the network is built

- **The tree.** Every node drains to its steepest receiver
  (`sp.down_neighbour[1]`), whatever `downhill_neighbours` is. Outflow nodes are
  sinks. The drainage area is Quagmire's `upstream_area`, so with several
  receivers it is the multiple-flow area.
- **Sums up the tree** ($L$, $\chi$) are done by pointer jumping: $\log_2$ of
  the longest path in vectorised passes.
- **Parallel runs.** In parallel the tree is gathered on every rank (one value
  per mesh node), and the fields are written back on each rank's own nodes.
  The plots are for one process.

## Checks (the steady state of `range`, $k_s = U/K = 100$ m, $\theta = 0.5$)

| Estimate | Value |
|---|---|
| $k_{sn} = S A^{\theta}$, median of the channels | 100.00 m |
| $k_{sn} = dz/d\chi$ (regression), median | 100.00 m |
| trunk $z(\chi)$ fit | 99.5 m, $R^2$ = 0.99998 |
| slope–area fit | $k_s$ = 100.2 m, $\theta$ = 0.500 |
| best $\theta_{\mathrm{ref}}$ ($\chi$ collinearity) | 0.50 |
| knickpoint $\chi$ after the uplift change vs $K A_0^m (t - t_0)$ | 0.51 / 1.02 / 1.49 / 1.97 / 3.00 m vs 0.5 / 1 / 1.5 / 2 / 3 m |
| sediment mass balance (`foreland`), export vs production − deposition | 6e-16 |
| exported volume, topography vs time-integrated rates (`foreland`, 3 Myr) | 899.1 vs 898.6 km³ |
