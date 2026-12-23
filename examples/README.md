# quagmire3 examples

Every example in one place. Each folder has its own `README.md` with a gallery (one or two typical figures per
example) and the details. Figures live in a `figures/` subfolder next to the examples that make them.

```
examples/
├── 1_Tutorials/               T  learn the API, in order
│   ├── T1_Meshes/                 surfaces: discs, point clouds, spheres, map projections
│   ├── T2_Flow/                   routing, catchments, depressions
│   ├── T3_SurfaceProcesses/       diffusion, erosion-deposition, landscape evolution, physical units
│   ├── T4_Coupling/               underworld3 Stokes coupled with quagmire3
│   └── T5_Analysis/               reading model output: profiles, chi, ksn, basins, sediment
├── 2_Benchmarks_Analytic/     B  checked against closed-form answers
├── 3_Benchmarks_Numerical/    N  quagmire3 alone: steady states, convergence, conservation, parallel, restart
├── 4_LEM_Comparison/          C  against FastScape, Landlab, goSPL
├── 5_WorkedExamples/          W  real regions and real DEMs
├── 6_Performance/             P  timing and scaling
├── WIP/                          work in progress
└── data/                         shared inputs (DEMs, rasters); see data/README.md
```

**Running an example.** Run each one from its own folder (`cd examples/<folder>`). The notebooks and scripts
add `src/` to `sys.path` relative to that folder.

**Test tiers** (proposed) say which examples can run as checks (see issue #6):

- **quick**: runs in a few minutes in a plain underworld3 + quagmire3 environment. These can run in CI.
- **slow**: needs no extra inputs, but takes 10 minutes or more (nightly, or before a release).
- **manual**: needs something CI does not have: external DEMs in `data/`, other LEMs (fastscapelib, Landlab,
  goSPL), the underworld3 coupling branch, or a cluster.

**Runtimes** are wall times on a 2-core laptop-class machine at each example's default size. A dash means the
example has not been timed.

## 1. Tutorials (`1_Tutorials/`)

| Example | What it shows | Runtime | Tier |
|---|---|---|---|
| [T1.1](1_Tutorials/T1_Meshes/T1.1-Topography-Meshes.ipynb) Topography meshes | a dome with channels; slope; RBF smoothing | – | quick |
| [T1.2](1_Tutorials/T1_Meshes/T1.2-Surface-Process-Meshes.ipynb) Surface-process meshes | upstream integrals, stream power, streamwise smoothing | – | quick |
| [T1.3](1_Tutorials/T1_Meshes/T1.3-Preprocessing-Surfaces.ipynb) Preprocessing surfaces | pits and lakes; patch fill and swamp fill | – | quick |
| [T1.4](1_Tutorials/T1_Meshes/T1.4-Manifold-Planet.ipynb) Manifold planet | a made-up planet on `SphericalManifold` and on a `SphericalShell` surface | – | quick |
| [T1.5](1_Tutorials/T1_Meshes/T1.5-Earth-SphericalManifold.ipynb) Earth on a spherical manifold | ETOPO1 Earth: rivers, basins, landscape evolution | – | manual (ETOPO1) |
| [T1.6](1_Tutorials/T1_Meshes/T1.6-Earth-SphericalShell.ipynb) Earth on a spherical shell | the same on the outer surface of a `SphericalShell` | – | manual (ETOPO1) |
| [T1.7](1_Tutorials/T1_Meshes/T1.7-Map-Projections.ipynb) Map projections | EPSG:4326 vs GDA2020/MGA; GeoJSON streams for QGIS | – | quick (pyproj) |
| [T2.1](1_Tutorials/T2_Flow/T2.1-Multiple-Downhill-Pathways.ipynb) Multiple downhill pathways | 1, 2, 3 receivers; cost against N | – | quick |
| [T2.2](1_Tutorials/T2_Flow/T2.2-Catchment-Analysis.ipynb) Catchment analysis | outflows, catchment labels and areas | – | quick |
| [T2.3](1_Tutorials/T2_Flow/T2.3-Depressions-and-Lagoons.ipynb) Depressions and lagoons | swamp fill, least-cost routing, flat gradients, outflow masks, breaching | – | quick |
| [T3.1](1_Tutorials/T3_SurfaceProcesses/T3.1-Linear-Diffusion.ipynb) Linear diffusion | half-space cooling against erfc; a diffusive inclusion | – | quick |
| [T3.2](1_Tutorials/T3_SurfaceProcesses/T3.2-NonLinear-Diffusion.ipynb) Nonlinear diffusion | slope-dependent creep clipping a ridge to $S_c$ | – | quick |
| [T3.3](1_Tutorials/T3_SurfaceProcesses/T3.3-Erosion-Deposition.ipynb) Erosion–deposition | stream power; three deposition laws | – | quick |
| [T3.4](1_Tutorials/T3_SurfaceProcesses/T3.4-Erosion-Deposition-Precipitation.ipynb) Erosion–deposition with precipitation | $P^d$, seasons, deposition coefficient $G$ | – | quick |
| [T3.5](1_Tutorials/T3_SurfaceProcesses/T3.5-Landscape-Evolution.ipynb) Landscape evolution | incision + creep time loop with output | – | quick |
| [T3.6](1_Tutorials/T3_SurfaceProcesses/T3.6-Physical-Units.ipynb) Physical units | km, mm/yr, kyr; steady state against U/K | – | quick |
| [T4.1](1_Tutorials/T4_Coupling/T4.1-Box-StickyAir-Coupling.ipynb) Box coupling | 3-D Stokes box with sticky air + quagmire3 surface | – | manual (uw3 coupling branch) |
| [T4.2](1_Tutorials/T4_Coupling/T4.2-Sphere-StickyAir-Coupling.ipynb) Sphere coupling | spherical shell with sticky air + quagmire3 surface | – | manual (uw3 coupling branch) |
| [T5.1](1_Tutorials/T5_Analysis/T5.1-Model-Outputs.ipynb) Model outputs | two models written with `write_timestep` (inputs of T5.2–T5.5) | – | quick |
| [T5.2](1_Tutorials/T5_Analysis/T5.2-Read-Outputs.ipynb) Read outputs | `ModelOutput`: fields and time series | – | quick (after T5.1) |
| [T5.3](1_Tutorials/T5_Analysis/T5.3-River-Profiles-Chi-ksn.ipynb) River profiles, χ, ksn | ksn = U/K, best θ, a knickpoint | – | quick (after T5.1) |
| [T5.4](1_Tutorials/T5_Analysis/T5.4-Basin-Analysis.ipynb) Basin analysis | basin metrics, hypsometry, basins through time | – | quick (after T5.1) |
| [T5.5](1_Tutorials/T5_Analysis/T5.5-Sedimentation.ipynb) Sedimentation | sediment budget, mass balance, deposits | – | quick (after T5.1) |

## 2. Analytic benchmarks (`2_Benchmarks_Analytic/`)

| Example | Checked against | Runtime | Tier |
|---|---|---|---|
| [B1](2_Benchmarks_Analytic/B1-FlowAccumulation.py) Flow accumulation | upstream area of a plane, a divergent cone, a convergent bowl | ~ 2 min | quick |
| [B1.2](2_Benchmarks_Analytic/B1.2-DownhillNeighbours.py) Downhill neighbours | SFD vs MFD: analytic wedge catchments; a 100 kyr run | ~ 5 min | quick |
| [B2](2_Benchmarks_Analytic/B2-PitFilling.py) Pit filling | analytic lake levels, areas and volumes | ~ 1 min | quick |
| [B3](2_Benchmarks_Analytic/B3-Catchments.py) Catchments | straight ridges and Voronoi divides | ~ 2 min | quick |
| [B4](2_Benchmarks_Analytic/B4-SurfaceProcesses.py) Surface processes | slope, kinematic wave, slope–area law (n = 1), Yuan deposition | ~ 1.5 min | quick |
| [B5](2_Benchmarks_Analytic/B5-SlopeChoices.py) Slope choices | nodal vs downstream slope; lowest vs steepest receivers | ~ 5 min | quick |

## 3. Numerical benchmarks (`3_Benchmarks_Numerical/`)

| Example | What must hold | Result | Runtime | Tier |
|---|---|---|---|---|
| [N1](3_Benchmarks_Numerical/N1-SteadyState-StreamPower.ipynb) Steady state, n ≠ 1 | $K A^m S^n = U$ at every node for n = 2/3, 1, 3/2, 2 | max residual 1e-4 (the stopping tolerance) | ~ 1.5 min | quick |
| [N2](3_Benchmarks_Numerical/N2-Convergence-Hillslope.ipynb) Convergence of hillslope diffusion | 2nd order in space; 1st (BDF1) / 2nd (BDF2) order in time | 2.06; 0.99 / 2.06 | ~ 15 min | slow |
| [N3](3_Benchmarks_Numerical/N3-Conservation.ipynb) Conservation | sediment budget over 1000 steps; hillslope volume | 4e-14 per step; 2e-11 at tol 1e-8 (4e-6 at 1e-4) | ~ 3 min | quick |
| [N4](3_Benchmarks_Numerical/N4-Parallel-Consistency.ipynb) Parallel consistency | 1, 2 and 4 ranks give the same landscape | 3e-10 at hillslope tol 1e-10; O(1) at 1e-4 | ~ 2 min | quick (MPI) |
| [N5](3_Benchmarks_Numerical/N5-Restart.ipynb) Restart | N + M steps = N, write, read, M | 2e-14 (BDF1); BDF2 needs the previous step | ~ 1 min | quick |

## 4. Comparison with other LEMs (`4_LEM_Comparison/`)

All need fastscapelib, Landlab and/or goSPL (`install_backends.sh`): tier **manual**.

| Example | Reproduces | Runtime |
|---|---|---|
| [C1](4_LEM_Comparison/C1-FlowRouting-vs-Fastscapelib.py) Flow routing vs fastscapelib | routing and accumulation on identical triangles | ~ 1.5 min |
| [C2](4_LEM_Comparison/C2-UpliftErosion-SteadyState.py) Uplift–erosion steady state | the FastScape demo (Braun & Willett 2013) | ~ 4 min |
| [C3](4_LEM_Comparison/C3-HillslopeDiffusion-Uplift.py) Hillslope diffusion with uplift | fastscapelib ADI; analytic sine series | ~ 4 min |
| [C4](4_LEM_Comparison/C4-EscarpmentRetreat.py) Escarpment retreat | passive margin, quagmire3 vs fastscapelib | ~ 1 min |
| [C5](4_LEM_Comparison/C5-ErosionDeposition-G.py) Erosion–deposition with G | Landlab `ErosionDeposition`; $(1+G)$ law | ~ 5 min |
| [C6](4_LEM_Comparison/C6-goSPL.py) goSPL side by side | steady state, escarpment, deposition | ~ 3.5 min |
| [C7](4_LEM_Comparison/C7-goSPL-Sphere.py) goSPL on a sphere | two uplifted continents to steady state | ~ 2 min |

## 5. Worked examples (`5_WorkedExamples/`)

All need DEMs in `data/`: tier **manual**. Runtimes are at the reduced sizes of `5_WorkedExamples/README.md`.

| Example | Region and data | Runtime |
|---|---|---|
| [W1](5_WorkedExamples/W1-ETOPO1-workflow.ipynb) ETOPO1 workflow | New Zealand, ETOPO1: meshing, filling, rivers | 87 s |
| [W1b](5_WorkedExamples/W1b-ETOPO1-highres-workflow.ipynb) ETOPO1, high resolution | Australia, ETOPO1 | 20 s |
| [W2](5_WorkedExamples/W2-ETOPO1-Tasmania.ipynb) Tasmania, ETOPO1 | rivers and the 15 largest catchments | 9 s |
| [W3](5_WorkedExamples/W3-GADEM9H-Tasmania.ipynb) Tasmania, GA 9″ DEM | hydrologically consistent DEM; flow paths | 94 s |
| [W4](5_WorkedExamples/W4-GADEM9H-Tasmania-Catchments.ipynb) Tasmania catchments | projected (MGA 55) mesh | 110 s |
| [W4p](5_WorkedExamples/W4p-GADEM9H-Tasmania-Catchments.ipynb) Tasmania catchments, quads | structured quadrilateral mesh | 212 s |
| [W4s](5_WorkedExamples/W4s-GADEM9H-Tasmania-Catchments.ipynb) Tasmania catchments, sphere | longitude–latitude on the sphere | 58 s |
| [W5](5_WorkedExamples/W5-GlobalModels.ipynb) Global models | the Earth with rainfall and runoff | 160 s |
| [W6](5_WorkedExamples/W6-Preliminary-crop.ipynb) Australia: crop, [sphere mesh](5_WorkedExamples/W6-spherical-mesh-of-Australia.ipynb), [stored meshes](5_WorkedExamples/W6-UsingStoredMeshes.ipynb) | a spherical mesh of Australia; reusing stored meshes | 4 s, 51 s, 100 s |
| [W7](5_WorkedExamples/W7-Diffusion.ipynb) Diffusion | diffusion and a small LEM on a stored mesh | 188 s |

## 6. Performance (`6_Performance/`)

| Example | Measures | Runtime | Tier |
|---|---|---|---|
| [P1](6_Performance/P1-FlowSolver.py) Flow solver | IDA-style KSP solve vs Quagmire's cascade: agreement, cost against mesh size, 1 and 2 ranks | ~ 20 min | slow |
| [P2](6_Performance/P2-RebuildCost.py) Rebuild cost | the network rebuild after a height change, stage by stage | ~ 5 min | slow (timing) |
| [P3](6_Performance/P3-Scaling.py) Scaling | strong / weak scaling of a planet run (`P3-run_scaling.sh`, `P3-plot_scaling.py`) | cluster | manual |

## WIP (`WIP/`)

Precipitation-driven erosion and the Australian monsoon (three versions of the notebook). Tier **manual**
(Australian DEM and river data).

---

# Details

Moved here from the main README (2026-12-23).

### Tutorials (`examples/1_Tutorials/`)

`examples/1_Tutorials/` starts from Quagmire's `jupyterbook/Tutorial` (meson-build branch), regrouped by topic
(`T1_Meshes`, `T2_Flow`, `T3_SurfaceProcesses`, `T4_Coupling`, `T5_Analysis`; `1_Tutorials/README.md` maps the
old `Ex*` names to the new ones).
The text is rewritten, k3d/lavavu views are replaced by matplotlib (`quagmire3.plot_fields`), and meshes come from
`uw.meshing`.

| Notebook | Content | UW3 pieces used |
|---|---|---|
| T1.1-Topography-Meshes | dome with channels, slope, RBF smoothing at three widths | `Quagmire`, `slope` (Projection), `rbf_smoothing` |
| T1.2-Surface-Process-Meshes | upstream integral, stream power, RBF vs streamwise smoothing, outflow analysis smooth vs rough | `upstream_integral`, `streamwise_smoothing`, `uw.function.evaluate` |
| T2.1-Multiple-Downhill-Pathways | N = 1, 2, 3 routing, cost vs N, dense D^k cascade | `downhill_neighbours`, `downhillMat`, `cumulative_flow(return_iterations=True)` |
| T1.3-Preprocessing-Surfaces | pits and lakes, patch fill, swamp fill, fill depth | `low_points_local_patch_fill`, `low_points_swamp_fill` |
| T2.2-Catchment-Analysis | swamp mountain, outflows, catchment labels and areas | `catchments()` |
| T3.1-Linear-Diffusion | half-space cooling vs erfc solution; 100× diffusivity inclusion with flux arrows | `uw.systems.Diffusion`, `evaluate_gradient` |
| T3.2-NonLinear-Diffusion | slope-dependent hillslope diffusivity clipping a steep ridge to S_c | `uw.systems.Diffusion` with κ(∇h), `deform_topography` |
| T3.3-Erosion-Deposition | stream power; local-equilibrium, saltation-length and ξ–q laws | `upstream_integral`, `ErosionDeposition` |
| T3.5-Landscape-Evolution | incision + hillslope diffusion time loop, optional output | `ErosionDeposition`, `uw.systems.Diffusion`, `mesh.write_timestep` |
| T1.4-Manifold-Planet *(new)* | a made-up planet on both a `SphericalManifold` and a `SphericalShell` surface: sea level, rivers, pit filling, drainage basins, erosion + Laplace–Beltrami diffusion, moving results onto the shell | `Quagmire(..., base_level=0)`, `extract_surface`, `plot_global_fields`, `plot_globe` (needs `cartopy`, `pyvista`) |
| T1.5-Earth-SphericalManifold *(new)* | the Earth (ETOPO1 from `data/`) on `SphericalManifold`: rivers, land pits, the ten largest drainage basins, landscape evolution, cartopy maps and pyvista globes | `sample_global_raster` (needs `rasterio`, `cartopy`, `pyvista`) |
| T1.6-Earth-SphericalShell *(new)* | the same Earth workflow on the outer surface of a `SphericalShell`, and writing the surface fields onto the shell with `prolongate` + `write_timestep` | `extract_surface`, `prolongate` |
| T2.3-Depressions-and-Lagoons *(new)* | a coastal catchment with a road and a lagoon closed by a beach berm (an ICOLL): no treatment, swamp fill, least-cost depression routing with flat gradients, the lagoon as an outflow, and breaching the road; how far the trunk strays from a winding creek bed | `Quagmire(..., depression_routing="least_cost")`, `set_outflow_mask`, `breach_depressions`, `water_level`, `low_points_swamp_fill` |
| T3.6-Physical-Units *(new)* | a block uplifted at 1 mm/yr and eroded by rivers and creep, all in physical units (mesh in km, rates in mm/yr, K in its own units, steps in kyr), run to steady state and checked against the slope–area law (k_s within 0.3 % of U/K) | `set_reference_quantities`, quantities as arguments, `erodibility_units`, `to_physical`, `estimate_dt(units=...)` |
| T1.7-Map-Projections *(new)* | a volcano given as a longitude–latitude DEM (EPSG:4326) routed on a mesh in degrees and on one in GDA2020 / MGA zone 56 (EPSG:7856): the degree mesh turns the steepest descent by up to 11.6°, the projected one by 0.02°; conformal vs equal-area areas; the network written as GeoJSON for QGIS | `utm_crs`, `transform_crs`, `sample_lonlat_grid`, `node_lonlat`, `scale_factors`, `equal_area_crs`, `write_streams_geojson` (needs `pyproj`) |

Differences from the Quagmire notebooks:

- **T3.1 (Ex7).** Quagmire's explicit, mask-based `DiffusionEquation` is replaced by the implicit finite-element
  `uw.systems.Diffusion` (theta = 0.5) with named boundary conditions, so the inclusion case needs no tiny
  timestep. The profiles match the erfc solution to 3e-3 at t = 0.01 and 2e-3 at t = 0.05. At t = 0.1 the
  fixed base temperature makes the half-space solution inexact.
- **T3.2 (Ex7a).** Quagmire's notebook repeats Ex7 under the non-linear title. This version implements the model it
  describes (κ rising sharply above a critical slope). The maximum slope falls from 1.5 to about 1.03 against
  S_c = 1.
- **T3.3 (Ex8).** For the ξ–q law the deposition term divides by the water discharge Q_w, as in the equation.
  Quagmire's notebook divided by the stream power.
- **T2.2 (Ex6).** Catchments use `sp.catchments()` and always follow steepest descent, so they are unique for any
  `downhill_neighbours`.
- **T2.1 (Ex4).** Its cost section counts cascade iterations. With the KSP flow solver (the default since 2026-11-18),
  pass `method="cascade"` to `cumulative_flow` to reproduce Quagmire's counts.
- **Saved outputs.** Notebooks run before 2026-11-16 used Quagmire's rules (lowest receivers, nodal slope, cascade),
  so re-running them now gives slightly different networks and erosion.
- **Resolution.** The default cell sizes (0.04–0.05 on an R = 5 disc) are coarser than Quagmire's 0.01–0.02,
  for speed. Lower `cell_size` at the top of each notebook for finer meshes.
- **Run each notebook from its own folder** (`examples/1_Tutorials/T*/`). It adds `../../../src` to `sys.path` to find `quagmire3`.

### Worked examples (`examples/5_WorkedExamples/`, Quagmire's W1–W7)

`examples/5_WorkedExamples/` follows Quagmire's `jupyterbook/WorkedExamples` (dev branch) notebook by notebook,
on real elevation data from `examples/data/`. See `examples/5_WorkedExamples/README.md` for the list, what changed and how
long each takes. They rest on four additions to `quagmire3`:

- `mesh_from_points(x, y, bmask)` / `mesh_from_spherical_points(lon, lat, bmask)`: Delaunay meshes of point
  clouds (Quagmire's `create_DMPlex_from_points` / `..._spherical_points`), with the `bmask == False` points as
  the `Outflow` boundary, which `Quagmire` uses by default;
- `interpolate_points` / `to_points`: data onto the mesh nodes and back onto the raster, by coordinates;
- `read_geotiff` / `write_geotiff` (rasterio), `icosahedral_points`;
- `uphill_propagation`, and `load_surface_mesh` / `read_surface_field` to reload a surface in 3-D.

### WIP: precipitation-driven erosion and the Australian monsoon

`examples/WIP/` (formerly `examples/Update/`) adds `quagmire3.ErosionDepositionPrecipitation`, the law of Husson et al. (2022, Eq. 1) and goSPL:
erosion $\epsilon P^d (PA)^m S^n$, the deposition coefficient $G$ (Yuan et al. 2019), uplift, and averaging over
seasons. The Ex8-style tutorial (formerly `Ex8P`) is now `1_Tutorials/T3_SurfaceProcesses/T3.4`; `WIP/` keeps a study of the monsoon's effect on Australia's erosion
and sediment delivery (`Australia-Monsoon-Landscapes`); see `examples/WIP/README.md`. Its quoted results
were obtained with the old defaults (nodal slope, lowest receivers); re-run before comparing absolute rates.

**Fix that affects earlier landscape-evolution loops:** `uw.systems.Diffusion` restarts from its own stored
solution, so `hillslope.solve` after an erosion step undid the erosion. Use `sp.diffuse(hillslope, dt)`; the
tutorials T1.4–T1.6 and T3.5, W7 and the scaling script (P3) now do. `sp.diffuse` carries the
solver history across external changes, so second-order time stepping (`Diffusion(order=2)`, BDF2) stays
second order (B4).

### Coupling: uw3 tectonics with surface processes

The coupling started here as `quagmire3.coupling` and now lives in underworld3 (`underworld3.coupling.lem`),
which also couples goSPL, FastScape and Landlab. quagmire3 enters it through
`underworld3.coupling.lem.backends.quagmire3.QuagmireModel`; `quagmire3.coupling` keeps its names as deprecated aliases.

- **Coupling scheme.** A staggered coupling in which the surface-process model owns a separate, finer, Eulerian surface. The Stokes velocity is averaged over the coupling interval. The topography is advected semi-Lagrangian and uplifted, then eroded and deposited by quagmire3, and fed back to uw3. The feedback is either a sticky-air material swap or ALE (top of the mesh moved to the surface).
- **Geometry.** Box and sphere.
- **Parallel.** All transfers are partition-independent.
- **Examples and tests.** `examples/1_Tutorials/T4_Coupling/` has a 3-D box and a spherical shell, on underworld3's API. `tests/test_coupling.py` covers tests A–H through the aliases, including parallel invariance on 1, 2 and 4 ranks.
- **See also.** `examples/1_Tutorials/T4_Coupling/README.md` maps the old names to underworld3's and lists the known limitations.

### Geomorphic analysis: `quagmire3.analysis` and `examples/1_Tutorials/T5_Analysis`

`quagmire3.analysis` (formerly `uwsp.qixiang`) analyses quagmire3 surfaces and saved model output, after
[UWG_QiXiang](https://github.com/NengLu/UWG_QiXiang) and [landspy](https://github.com/geolovic/landspy).

| Class | What it does |
|---|---|
| `ModelOutput`, `write_output` | finds the steps and fields of `mesh.write_timestep` output (with the model times if written by `write_output`), rebuilds the mesh, reads fields into MeshVariables, loads a step as a `Quagmire` |
| `RiverNetwork` | steepest-descent tree: flow distance, $\chi$, $k_{sn}$ (slope–area $S A^{\theta}$ and regression $dz/d\chi$), Strahler order, heads, trunks and tributaries, $\theta$ sensitivity, slope–area fit |
| `Basins` | per basin: area, relief, hypsometric curve and integral, mean slope and $k_{sn}$, drainage density, elongation |
| `SedimentBudget` | eroded, deposited and exported volumes from the topography and from the saved rates, $Q_s = \int_{\mathrm{up}} (E - D)\,dA$, river-mouth fluxes, deposits by basin |

The fields are MeshVariables and the definitions sympy expressions of them, with $\theta_{\mathrm{ref}}$
and $A_0$ as `uw.expression`. The tutorials `examples/1_Tutorials/T5_Analysis/T5.1`–`T5.5` check the tools
against the analytic steady state of uplift against stream power ($k_{sn} = U/K$ and best $\theta = m/n$),
follow a knickpoint at $\chi = K A_0^m t$, and close the sediment mass balance of a range and its foreland
(see `examples/1_Tutorials/T5_Analysis/README.md`).
Their figures (`plot_chi_map`, `plot_ksn_map`, `plot_profiles`, `plot_basins`, `plot_hypsometry`,
`plot_sediment_budget`, ...) are in `quagmire3.vis`.

### Benchmarks: what they cover

`examples/2_Benchmarks_Analytic/` tests the core algorithms against closed-form answers:

- **B1, flow accumulation:** plane, divergent cone and convergent bowl.
- **B1.2, downhill neighbours:** SFD against MFD routing, with figures in the style of Quagmire and goSPL, analytic wedge catchments, and a 100 kyr landscape-evolution comparison.
- **B2, pit filling:** analytic lake levels, areas and volumes.
- **B3, catchments:** straight ridges and Voronoi divides.
- **B4, surface processes:** slope, diffusion, kinematic wave, the steady-state slope–area law, and Yuan deposition.
- **B5, slope choices:** nodal against downstream slope, and lowest against steepest receivers: accuracy, stability and the steady state.
`examples/6_Performance/` measures cost:

- **P1, flow solver:** the IDA-style KSP solve against Quagmire's cascade for upstream integrals: agreement, cost against mesh size (ILU(0) and the exact flow-order block solve), and a landscape-evolution run on 1 and 2 ranks.
- **P2, rebuild cost:** the network after each height change, stage by stage, before and after the changes of `docs/Flow_solver_KSP_vs_cascade.md` §3.4; the receivers and the downhill matrix are checked against the former implementation.
- **P3, scaling:** strong and weak scaling of a planet run (cluster).

`examples/3_Benchmarks_Numerical/` checks what must hold without a closed-form field (2026-12-23):

- **N1, steady state for n ≠ 1:** $K A^m S^n = U$ at every node for n = 2/3, 1, 3/2, 2 (residual 1e-4, the stopping tolerance).
- **N2, convergence of hillslope diffusion:** second order in space; first order in time with `order=1`, second with `order=2` (BDF2). `theta` has no effect.
- **N3, conservation:** the sediment budget with deposition closes to 4e-14 per step over 1000 steps; hillslope volume drifts 4e-6 at solver tolerance 1e-4, 2e-11 at 1e-8 (now the `HillslopeDiffusion` default).
- **N4, parallel consistency:** 1, 2 and 4 ranks agree to 1e-10 at hillslope tolerance 1e-10; at 1e-4 the partition-dependent creep step changes whole tributaries after 100 steps.
- **N5, restart:** exact (2e-14) with `order=1`; a BDF2 run needs the previous step written too.

`examples/4_LEM_Comparison/` compares quagmire3 with other landscape evolution models:

- runs fastscapelib (FastScape) and Landlab side by side (C1–C5): routing on identical triangles, the uplift–erosion steady state, diffusion with uplift, escarpment retreat, and erosion–deposition with $G$;
- runs goSPL on the same triangles (C6): steady state, escarpment retreat and deposition with $G$, plus goSPL's per-phase cost profile;
- runs goSPL and quagmire3 on the same spherical mesh (C7): global routing and the steady state of two uplifted continents;
- `LEM_comparison.md` compares quagmire3, Quagmire, Badlands, goSPL, FastScape and Landlab by function and method.


### Defaults changed by the benchmarks

The benchmarks led to these changes in quagmire3:

- **Steepest-descent receivers.** `Quagmire(..., neighbour_rule="slope")` is now the **default**. Use `"height"` for Quagmire's lowest-neighbour rule.
- **Upwind slope.** `ErosionDeposition` and `ErosionDepositionPrecipitation(..., slope="downstream")` are now the **default**. The bed slope to the steepest receiver comes from `sp.downstream_slope()`. Use `slope="nodal"` for Quagmire's `sp.slope`, which makes explicit stream power unstable (B4, B5).
- **Flow solver** (2026-11-18). `Quagmire(..., flow_solver="ksp")` is now the **default**. `cumulative_flow` solves $(\mathbf I - \mathbf D)\mathbf a = \mathbf v$ with PETSc (Richardson + block-Jacobi ILU(0), warm-started) instead of Quagmire's cascade, which stays available as `"cascade"`. Same results, 4–9× faster per solve (P1).
- **Diffusion history.** `sp.diffuse` no longer resets the solver history, so `Diffusion(order=2)` stays second order in time.
- **Faster network rebuild** (2026-11-29; `docs/Flow_solver_KSP_vs_cascade.md` §3.4–3.5, P2). After each height change: direct writes into the MeshVariables' PETSc vectors; cached neighbour distances and `argmax` receivers; one CSR assembly of the downhill matrix, updated in place when the receivers are unchanged; an exact flow-order block solve on one rank (`flow_pc`). The networks are identical to before. A rebuild is 3.5–5× cheaper in serial (330 → 65–83 ms at 126k nodes, one receiver; 458 → 116–128 ms with three) and 2–2.5× on 2 ranks; the 100 kyr P1 run takes 3.1 s instead of 22.8 s. **Changed behaviour:** `sp.upstream_area` and `sp.slope` are filled when read (properties); call `sp.refresh_fields()` before code that reads them through `mesh.vars`.

Notebooks run before 2026-11-16 used Quagmire's rules, so their saved outputs will differ. Calibrated
erodibilities (e.g. Husson et al. 2022) should be re-checked: the nodal slope of an incised channel is about twice
its bed slope (B5).

**Background notes.**

- `docs/quagmire3_summary.md`: the overview, with tables and figures from the examples, tests and benchmarks.
  It includes `docs/figures/receiver_rules.png`, which shows the lowest and the steepest receiver rules side by side.
- `docs/Slope_rules_analysis.md`: why slope-based rules were chosen, with the evidence from the benchmarks.
- `docs/IDA_vs_Quagmire.md`: Quagmire's flow cascade compared with IDA (Richardson et al. 2014), measured in quagmire3 (then uwsp).

See the README of each folder for the results, and `examples/README.md` for the index.
