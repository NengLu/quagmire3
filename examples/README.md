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
