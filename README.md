# CouplingQuagmire — quagmire3: Quagmire surface processes on underworld3

`quagmire3` rebuilds Quagmire's flow-routing surface (`TopoMesh` + `TriMesh` + `equation_systems`) on top of an
underworld3 (development branch) mesh, and adds surface-process equations, coupling to uw3 tectonics and
geomorphic analysis. The package was called `uwsp` until 2026-12-17.

## Installation

quagmire3 is pure Python (a `src/` layout) and installs into the Python environment of your underworld3
build. `install.sh` does it in one step: it finds that environment, checks its underworld3 has what
quagmire3 needs, installs quagmire3 (editable), and checks the import.

```bash
cd quagmire3
./install.sh --uw ~/env/uw3coupling        # from anywhere: uses that underworld3 build's ./uw environment
# or, inside `./uw shell`:
./install.sh
```

| Option | |
|---|---|
| `--uw DIR` | the underworld3 folder that has the `./uw` script (or set `UW3_DIR`) |
| `--extras plotting,dem,analysis,geo` | also install matplotlib / cartopy / pyvista, rasterio, h5py / pandas, pyproj (map projections) |
| `--test`, `--test-all` | run the quick tests (import, mesh, flow) or the whole suite afterwards |
| `--uninstall` | remove quagmire3 (and the old `uwsp`) |

Without the script, the same is one command, since `./uw` runs any other command in its environment:

```bash
cd ~/env/uw3coupling && ./uw python -m pip install --no-build-isolation --no-deps -e <path to quagmire3>
```

- **Editable install.** Python reads the package from `src/`, so changes to the code need no reinstall.
- **`--no-deps`.** Keeps pip from replacing the environment's NumPy, PETSc or mpi4py.
- **Optional packages.** `--extras geo` installs pyproj (map projections); `--extras dem` rasterio
  (GeoTIFF reading and `sample_raster`).
- **Requirements.** quagmire3 needs an underworld3 with the compiled plex helpers
  (`underworld3.utilities._plex_topology`, on its `development` branch); `quagmire3.coupling` also
  needs `underworld3.coupling.lem`, on the branch `feature/surface-coupling` of `jcgraciosa/underworld3`. `install.sh` and `import quagmire3` say so
  when they are missing.
- **Without installing.** The examples and tests add `src/` to `sys.path`, so they also run from a clone.

### The other surface-process backends: goSPL, Landlab, fastscapelib

underworld3's coupling can also run goSPL, Landlab and fastscapelib (`LEM.create("gospl", LEMBox(...), ...)`),
and `examples/4_LEM_Comparison` compares quagmire3 with them. `install_backends.sh` installs them into the
same environment:

```bash
./install_backends.sh --uw ~/env/uw3coupling              # all three
./install_backends.sh --uw ~/env/uw3coupling gospl        # only some: gospl, landlab, fastscape
./install_backends.sh --uw ~/env/uw3coupling --check      # which backends this environment can use
```

| Option | |
|---|---|
| `--uw DIR` | the underworld3 folder (or set `UW3_DIR`); without it, the `python` on PATH (e.g. in `./uw shell`) |
| `--gospl-src SRC` | a local goSPL checkout or pip URL (default: `git+https://github.com/jcgraciosa/gospl.git@uw3-coupling`) |
| `--check` | only report, through `available_backends()` |
| `--uninstall` | remove the named backends |

- **goSPL.** Must be the fork with the coupling patches (`Model.advance`, `setTectonics`); the release on PyPI
  lacks them, and `--check` says so. It is compiled with meson and needs `gfortran`, from the environment or the
  system (`sudo apt install gfortran`).
- **Landlab, fastscapelib.** Wheels from PyPI.
- **The environment's core stays.** pip is held to the installed numpy, scipy, petsc4py, mpi4py, h5py and sympy
  by a constraints file.

The package follows the steps of a model:

| Step | Module | What is in it |
|---|---|---|
| 0. physical units | `quagmire3.units` | quantities in, model units inside: `to_model`, `to_physical`, `model_scale`, `erodibility_units` |
| 1. build the surface | `quagmire3.mesh` | meshes from points (`DelaunayMesh`, `SphericalDelaunayMesh`), icosahedral points, the vertex graph (`MeshTopology`), `lonlat_to_xyz`, `interpolate_points`; GeoTIFF reading/writing and global DEM sampling (`mesh.dem`); map projections, EPSG codes and GeoJSON output (`mesh.geo`, pyproj) |
| 2. rivers | `quagmire3.flow` | `Quagmire`: flow routing, upstream integrals, pit filling, least-cost depression routing with flat gradients, breaching, outflow masks (lagoons), moving (Lagrangian) surfaces, catchments, smoothing; the exact flow-order block solve of its KSP; `ntriw` |
| 3. surface-process equations | `quagmire3.systems` | `fluvial`: `ErosionDeposition`, `ErosionDepositionPrecipitation`; `hillslope`: `HillslopeDiffusion` (linear, nonlinear, threshold creep) |
| 4. tectonics | `quagmire3.coupling` | deprecated aliases of `underworld3.coupling.lem` |
| 5a. analysis | `quagmire3.analysis` | `ModelOutput` / `write_output`, `RiverNetwork` (χ, ksn, profiles), `Basins`, `SedimentBudget` |
| 5b. figures | `quagmire3.vis` | `maps` (fields, channels, χ / ksn, basins), `profiles` (long profiles, χ plots, slope–area, hypsometry, budgets), `globe` (pyvista) |

The main names are also at the top: `from quagmire3 import Quagmire, ErosionDepositionPrecipitation,
HillslopeDiffusion, RiverNetwork, plot_fields`. Imports go one way, mesh → flow → systems → coupling; analysis
and vis may use any of them.

- **No stripy.** The mesh comes from `uw.meshing` (gmsh) or from points (`quagmire3.DelaunayMesh`). Cells,
  the neighbour graph, nodal areas, nodal gradients and boundary nodes are read from the mesh's DMPlex
  (`quagmire3.mesh.MeshTopology`, one layer of overlap).
- **UW3 functions where they exist.** MeshVariables for every field, an area-weighted nodal gradient (or
  optionally `uw.systems.Projection`) for the slope,
  `uw.systems.Diffusion` for hillslope diffusion, `uw.function.evaluate` for sympy expressions,
  `uw.kdtree.KDTree` for the RBF neighbour cloud, and the plex helpers `closure_points`, `section_offsets`,
  `fill_section`, `label_stratum_indices` from `underworld3.utilities`.
- **UW3 style.** Fields are MeshVariables accessed through `.array[:, 0, 0]`, coordinates through
  `var.coords` / `mesh.X`, results go into MeshVariables usable in sympy (`var.sym[0]`), parameters are
  `uw.expression`, private helpers start with `_`, docstrings use NumPy/Sphinx style with `:math:`, and output
  goes through `uw.pprint`.
- **Beyond Quagmire.**
  - physical units throughout (underworld3 quantities and reference quantities), and map projections (EPSG codes, UTM / MGA, equal-area) for real DEMs;
  - depressions routed along the real bed instead of filled, flat gradients, breaching of road embankments, lagoons as outflows;
  - precipitation-driven erosion with deposition (goSPL / Husson et al. 2022);
  - slope-dependent hillslope creep (`HillslopeDiffusion`);
  - coupling to uw3 tectonics (box and sphere), now in underworld3;
  - spherical surfaces;
  - six benchmarks against analytic solutions;
  - geomorphic analysis of model output: river profiles, $\chi$, $k_{sn}$, basins, sediment budgets.
- **New defaults (since 2026-11-16/18), chosen from the benchmarks.**
  - steepest-descent receivers;
  - an upwind bed slope in stream power;
  - an IDA-style PETSc solve for upstream integrals.

  Each change is listed under "Defaults changed by the benchmarks" below, with how to get Quagmire's behaviour back.
- **Overview.** `docs/quagmire3_summary.md` summarises the algorithms, benchmarks, examples and tests, with figures.

```
CouplingQuagmire/
├── src/
│   └── quagmire3/
│       ├── __init__.py
│       ├── units.py           # 0. physical units: to_model, to_physical, erodibility_units
│       ├── mesh/              # 1. build the surface
│       │   ├── points.py      #    DelaunayMesh, SphericalDelaunayMesh, icosahedral points
│       │   ├── topology.py    #    MeshTopology: cells, edges, boundary nodes, areas, gradients
│       │   ├── meshing.py     #    lonlat_to_xyz, interpolate_points, deprecated aliases
│       │   ├── dem.py         #    read/write GeoTIFF, sample global rasters
│       │   └── geo.py         #    map projections (pyproj): EPSG transforms, UTM / MGA, equal-area, GeoJSON
│       ├── flow.py            # 2. Quagmire (routing, upstream integrals, pit filling, depression routing,
│       │                      #    flat gradients, breaching, outflow masks, smoothing),
│       │                      #    exact flow-order block solve (hybrid IDA), ntriw and neighbour tables
│       ├── systems/           # 3. surface-process equations
│       │   ├── fluvial.py     #    ErosionDeposition, ErosionDepositionPrecipitation
│       │   └── hillslope.py   #    HillslopeDiffusion
│       ├── coupling/          # 4. tectonics: aliases of underworld3.coupling.lem
│       ├── analysis/          # 5a. outputs.py, network.py, basins.py, sediment.py
│       └── vis/               # 5b. maps.py, profiles.py, globe.py
├── data/                      # DEMs used by the examples (ETOPO1, GA 9s DEM of Tasmania, ...)
├── docs/
│   ├── quagmire3_summary.md   # overview: algorithms, benchmarks, examples, tests, Quagmire vs quagmire3 (with figures)
│   ├── Slope_rules_analysis.md   # why steepest receivers and the downstream slope are the defaults
│   ├── IDA_vs_Quagmire.md     # Quagmire's cascade vs IDA; the KSP flow solver
│   ├── Depressions_flats_breaching.md   # swamp fill, least-cost routing, flat gradients, breaching, outflow masks
│   └── figures/               # receiver_rules.png, depression_methods.png, flat_gradients.png (+ their scripts)
├── install.sh                 # installs quagmire3 into an underworld3 environment
├── install_backends.sh        # installs goSPL, Landlab, fastscapelib there too (the other coupling backends)
├── examples/                  # see examples/README.md: one line per example, runtime, test tier
│   ├── 1_Tutorials/           # T: T1_Meshes, T2_Flow, T3_SurfaceProcesses, T4_Coupling, T5_Analysis
│   ├── 2_Benchmarks_Analytic/ # B1-B5: routing, pit filling, catchments, surface processes, slope rules
│   ├── 3_Benchmarks_Numerical/ # N1-N5: steady state n != 1, convergence, conservation, 1/2/4 ranks, restart
│   ├── 4_LEM_Comparison/      # C1-C7: quagmire3 vs fastscapelib / Landlab / goSPL; LEM_comparison.md
│   ├── 5_WorkedExamples/      # W1-W7: Quagmire's worked examples on real DEMs
│   ├── 6_Performance/         # P1 flow solver, P2 rebuild cost, P3 parallel scaling
│   ├── WIP/                   # work in progress: precipitation-driven erosion; the Australian monsoon
│   └── data/                  # shared DEMs and rasters (not in git; see data/README.md)
├── locallog/                  # a summary of each set of changes
├── scripts/test.sh            # runs the tests file by file (--p N: again on N ranks); CI runs it
└── tests/                     # one file per step; every test has a level and a tier
    ├── test_import.py         # the package, its modules, the names at the top
    ├── test_mesh.py           # building surfaces, writing and reloading them, mesh helpers
    ├── test_flow.py           # drainage, upstream integrals, solvers, receivers, catchments, pits, smoothing
    ├── test_units_geo.py      # physical units (quantities in, model units inside) and map projections
    ├── test_surface_processes.py   # fluvial erosion / deposition, hillslope diffusion
    ├── test_analysis.py       # output reading, river networks, basins, sediment budgets, figures
    ├── test_coupling.py       # coupling tests A-H (+ coupling_cases.py, coupling_parallel_case.py)
    ├── test_parallel.py       # a standalone run on 1, 2 and 4 ranks; a river across ranks (+ parallel_case.py)
    ├── test_benchmarks.py     # known answers: convergence rate, spherical harmonics, n != 1, 100-step budgets
    └── _helpers.py, conftest.py
```

## Tutorials (`examples/1_Tutorials/`)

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

## Worked examples (`examples/5_WorkedExamples/`, Quagmire's W1–W7)

`examples/5_WorkedExamples/` follows Quagmire's `jupyterbook/WorkedExamples` (dev branch) notebook by notebook,
on real elevation data from `examples/data/`. See `examples/5_WorkedExamples/README.md` for the list, what changed and how
long each takes. They rest on four additions to `quagmire3`:

- `mesh_from_points(x, y, bmask)` / `mesh_from_spherical_points(lon, lat, bmask)`: Delaunay meshes of point
  clouds (Quagmire's `create_DMPlex_from_points` / `..._spherical_points`), with the `bmask == False` points as
  the `Outflow` boundary, which `Quagmire` uses by default;
- `interpolate_points` / `to_points`: data onto the mesh nodes and back onto the raster, by coordinates;
- `read_geotiff` / `write_geotiff` (rasterio), `icosahedral_points`;
- `uphill_propagation`, and `load_surface_mesh` / `read_surface_field` to reload a surface in 3-D.

## WIP: precipitation-driven erosion and the Australian monsoon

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

## Coupling: uw3 tectonics with surface processes

The coupling started here as `quagmire3.coupling` and now lives in underworld3 (`underworld3.coupling.lem`),
which also couples goSPL, FastScape and Landlab. quagmire3 enters it through
`underworld3.coupling.lem.backends.quagmire3.QuagmireModel`; `quagmire3.coupling` keeps its names as deprecated aliases.

- **Coupling scheme.** A staggered coupling in which the surface-process model owns a separate, finer, Eulerian surface. The Stokes velocity is averaged over the coupling interval. The topography is advected semi-Lagrangian and uplifted, then eroded and deposited by quagmire3, and fed back to uw3. The feedback is either a sticky-air material swap or ALE (top of the mesh moved to the surface).
- **Geometry.** Box and sphere.
- **Parallel.** All transfers are partition-independent.
- **Examples and tests.** `examples/1_Tutorials/T4_Coupling/` has a 3-D box and a spherical shell, on underworld3's API. `tests/test_coupling.py` covers tests A–H through the aliases, including parallel invariance on 1, 2 and 4 ranks.
- **See also.** `examples/1_Tutorials/T4_Coupling/README.md` maps the old names to underworld3's and lists the known limitations.

## Geomorphic analysis: `quagmire3.analysis` and `examples/1_Tutorials/T5_Analysis`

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

## Depressions, flats, embankments and lagoons

Where the ground gives water no downhill way out, quagmire3 offers more than Quagmire's swamp fill
(which raises a depression to a cone about its spill point, so the rivers cross it in straight lines).
See `docs/Depressions_flats_breaching.md` (with figures) and `examples/1_Tutorials/T2.3-Depressions-and-Lagoons.ipynb`.

| Method | Call | Changes heights? |
|---|---|---|
| least-cost routing (r.watershed-style priority flood): depressions drain along the real bed | `Quagmire(..., depression_routing="least_cost")` | no |
| flat gradients (Garbrecht & Martz 1997; Barnes et al. 2014): exactly flat patches drain along their middle | `flat_routing="gradients"` (default with least-cost routing) | no |
| breaching (Lindsay 2016): narrow, low barriers such as road embankments are cut where the creek meets them | `sp.breach_depressions(max_depth, max_length)` | lowers, along the cuts |
| outflow mask: lagoons, lakes or the sea as sinks, rivers end at the shore | `outflow_mask=m` / `sp.set_outflow_mask(m)` | no |
| moving surface (Lagrangian): rivers carried with the crust | `mesh.deform(...)` with `RemeshPolicy.CARRY`, then `sp.update_geometry()` | no |

```python
sp = Quagmire(mesh, downhill_neighbours=1, depression_routing="least_cost")
sp.set_topography(dem)                                  # unfilled
sp.set_outflow_mask(inside_lagoon)                      # 1 inside water-body polygons
sp.breach_depressions(max_depth=uw.quantity(3, "m"), max_length=uw.quantity(200, "m"))
```

## Physical units

quagmire3 follows underworld3's units system. With reference quantities, meshes are built in km and
every dimensional argument (heights, rainfall, uplift, erodibility, diffusivity, time steps, base level,
breaching limits) takes a quantity, converted once to model units; plain numbers are model units, as
before. A quantity of the wrong dimension is refused. Results are model numbers; `to_physical` turns them
into quantities. The numerics are unchanged, and the physical result does not depend on the reference
quantities (tested to 1e-8 m). See `examples/1_Tutorials/T3.6-Physical-Units.ipynb`.

```python
import underworld3 as uw, quagmire3
from quagmire3 import Quagmire, ErosionDepositionPrecipitation, HillslopeDiffusion, to_physical

uw.get_default_model().set_reference_quantities(length=uw.quantity(10, "km"), time=uw.quantity(1, "Myr"))
km = uw.units.km
mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0 * km, 0 * km), maxCoords=(20 * km, 10 * km), cellSize=0.4 * km)
sp = Quagmire(mesh, downhill_neighbours=1, outflow_boundaries=["Bottom", "Top"])
sp.set_topography(heights_in_metres * uw.units.m)

rivers = ErosionDepositionPrecipitation(
    sp, precipitation=uw.quantity(1, "m/yr"), m=0.5, n=1, d=0,
    erodibility=uw.quantity(5e-5, quagmire3.erodibility_units(0.5, 0)),     # m^-0.5 yr^-0.5
    uplift=sp.mask.array[:, 0, 0] * uw.units.Quantity(1, "mm/yr"))          # base level held
creep = HillslopeDiffusion(sp, diffusivity=uw.quantity(0.01, "m**2/yr"))
dt = rivers.estimate_dt(units="kyr")                                        # a quantity in kyr
rivers.solve(timestep=dt)
creep.solve(timestep=dt)
print(to_physical(sp.topography.array[:, 0, 0].max(), "m"))
```

- Variables stay in model units inside (underworld3's strict units refuse plain writes to variables with
  units); read them with `to_physical(values, units)`.
- A model's reference quantities are fixed once it has a mesh: use `uw.reset_default_model()` to change them.

## Map projections

A quagmire3 surface is planar: distances, slopes and drainage areas come from its coordinates, which must
be lengths. Degrees are not (a degree of longitude is cos φ of a degree of latitude), so a mesh in
longitude–latitude turns the steepest descent by up to ~12° at 35° latitude. Build regional surfaces in a
projected CRS in metres and move data with `quagmire3.mesh.geo` (needs `pyproj`: `./install.sh --extras geo`).
See `examples/1_Tutorials/T1.7-Map-Projections.ipynb`.

| Function | Does |
|---|---|
| `transform_crs(x, y, from_crs, to_crs)` | points between any two CRS: `"EPSG:4326"`, `"EPSG:7856"`, PROJ strings |
| `utm_crs(lon, lat, datum="WGS 84")` | the UTM zone (EPSG:326zz / 327zz); `datum="GDA2020"`: MGA (EPSG:78zz) |
| `equal_area_crs(lon0, lat0)` | Lambert azimuthal equal-area: exact drainage areas |
| `scale_factors(x, y, crs)` | how much a projection stretches lengths and areas (UTM/MGA: < 0.1 %) |
| `sample_lonlat_grid(...)`, `sample_raster(path, x, y, crs)` | a geographic grid or a GeoTIFF in any CRS, sampled at projected nodes |
| `node_coordinates(sp, "m")`, `node_lonlat(sp, crs)` | the mesh nodes in metres or on the map (also for meshes with units) |
| `stream_segments(sp, threshold)`, `write_streams_geojson(path, sp, threshold, crs, to_crs)` | the river network, e.g. for QGIS |

```python
crs = quagmire3.utm_crs(150.3, -35.6, datum="GDA2020")              # "EPSG:7856"
mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(x0, y0), maxCoords=(x1, y1), cellSize=25.0)   # metres
sp = Quagmire(mesh, downhill_neighbours=1, depression_routing="least_cost")
lon, lat = quagmire3.transform_crs(*np.asarray(sp.topography.coords).T, crs, "EPSG:4326")
sp.set_topography(quagmire3.sample_lonlat_grid(lon_axis, lat_axis, dem, lon, lat))
quagmire3.write_streams_geojson("streams.geojson", sp, threshold=uw.quantity(0.25, "km**2"), crs=crs)
```

underworld3's development branch has a design for geographic coordinates (`mesh.geo`, `from_crs`) but no
implementation yet; quagmire3 uses pyproj directly until it does.

## Quick start

```python
import sympy, underworld3 as uw
from quagmire3 import Quagmire, ErosionDepositionPrecipitation, HillslopeDiffusion

mesh = uw.meshing.Annulus(radiusOuter=7.0, radiusInner=0.0, cellSize=0.2)
sp = Quagmire(mesh, downhill_neighbours=2)          # steepest receivers, KSP flow solver (defaults)

x, y = mesh.X
sp.set_topography(sympy.exp(-0.025 * (x**2 + y**2) ** 2) + 0.5 * (1 - 0.2 * sympy.sqrt(x**2 + y**2)))

Q = sp.upstream_integral(sp.topography.sym[0] ** 2, name="Q")      # MeshVariable
stream_power = Q.sym[0] ** 2 * sp.slope.sym[0] * sp.mask.sym[0]    # sympy expression
smooth = sp.streamwise_smoothing(stream_power)                     # MeshVariable

# stream-power erosion (downstream bed slope by default) + hillslope creep
erosion = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=0.5, n=1.0, d=0.0, erodibility=1.0e-3, G=1.0)
hillslope = HillslopeDiffusion(sp, diffusivity=1.0e-3)   # law="nonlinear" / "threshold": slope-dependent creep
for step in range(10):
    dt = min(0.5 * erosion.estimate_dt(), hillslope.estimate_dt())
    erosion.solve(timestep=dt)            # mid-point step of U - E + D, rebuilds the network
    hillslope.solve(timestep=dt)          # sp.diffuse(...) underneath: see "WIP" below
```

`HillslopeDiffusion` is a `uw.systems.Diffusion` on `sp.topography` (`hillslope.solver`). With a solver of
your own, step it with `sp.diffuse(solver, dt)`, not `solver.solve()`.

To reproduce the original Quagmire choices:

```python
sp = Quagmire(mesh, downhill_neighbours=2, neighbour_rule="height", flow_solver="cascade")
erosion = ErosionDepositionPrecipitation(sp, ..., slope="nodal")
```

## Quagmire → quagmire3

| Quagmire | quagmire3 / underworld3 |
|---|---|
| `meshtools.elliptical_mesh`, `create_DMPlex*` (stripy) | `uw.meshing.Annulus`, `UnstructuredSimplexBox`, ... |
| `create_DMPlex_from_points(x, y, bmask)` | `quagmire3.mesh_from_points(x, y, bmask)` (scipy Delaunay) |
| `create_DMPlex_from_spherical_points(lon, lat, bmask)` | `quagmire3.mesh_from_spherical_points(lon, lat, bmask)` |
| `create_DMDA(...)` | `uw.meshing.StructuredQuadBox(...)` |
| `QuagMesh(DM, downhill_neighbours=N)` | `Quagmire(mesh, downhill_neighbours=N, outflow_boundaries=None, base_level=None, neighbour_rule="slope", flow_solver="ksp", flow_pc="auto")` |
| receivers: the N lowest neighbours | `neighbour_rule="slope"` (default): the N steepest; `"height"`: Quagmire's lowest |
| `sTriMesh` (spherical, stripy) | `Quagmire` on a 2-manifold mesh: `SphericalManifold` or `shell.extract_surface("Upper")` |
| `mesh.tri.simplices`, `mesh.coords` | `sp.simplices`, `sp.topography.coords` |
| `mesh.natural_neighbours[i]`, `node_neighbours(i)` | `sp.node_neighbours(i)` |
| `_fortran.ntriw`, `mesh.area`, `pointwise_area` | `quagmire3.ntriw`, `sp.nodal_area` |
| `mesh.bmask`, `mesh.mask` | `sp.mask` (1 interior, 0 outflow boundary) |
| `with mesh.deform_topography(): mesh.topography.data = h` | `sp.set_topography(expr)` or `with sp.deform_topography(): ...` |
| `mesh.slope` (stripy spline gradient) | `sp.slope`: length of the area-weighted nodal gradient (`slope_method="nodal"`, default) or an L2 projection of `|∇h|` (`"projection"`) |
| — | `sp.downstream_slope(kind="steepest")`: upwind bed slope (drop to the steepest receiver / distance) |
| `mesh.upstream_area` | `sp.upstream_area` |
| `upstream_integral_fn(fn)` | `sp.upstream_integral(fn)` |
| `cumulative_flow(array)` (cascade $\sum_n \mathbf D^n \mathbf v$) | `sp.cumulative_flow(array)` (graph arrays): PETSc KSP on $(\mathbf I-\mathbf D)\mathbf a=\mathbf v$, warm-started; `method="cascade"` for Quagmire's loop |
| `downhill/uphill/streamwise_smoothing_fn(fn)` | `sp.downhill_smoothing`, `sp.uphill_smoothing`, `sp.streamwise_smoothing` |
| `build_rbf_smoother(d, i).smooth_fn(fn)` | `sp.rbf_smoothing(fn, delta=d, iterations=i)` |
| `identify_low_points`, `identify_global_low_points`, `identify_outflow_points`, `identify_flat_spots` | same names |
| `low_points_local_patch_fill`, `low_points_local_flood_fill`, `low_points_swamp_fill` | same names |
| — | `Quagmire(..., depression_routing="least_cost")`: route through pits and flats along the lowest path of the unfilled surface (r.watershed-style priority flood), instead of filling them; `sp.water_level`, `sp.depression_nodes` |
| — | `flat_routing="gradients"` (default with least-cost routing): exactly flat patches drain towards their outlets and away from higher ground (Garbrecht & Martz 1997; Barnes et al. 2014); `flat_tolerance` |
| — | `sp.breach_depressions(max_depth, max_length)`: least-cost breaching (Lindsay 2016) of pits through the cheapest part of their rim, e.g. road embankments without culverts |
| — | **Physical units**: every dimensional argument takes a number (model units) or a quantity (`uw.quantity(1, "mm/yr")`), converted with the model's reference quantities; `quagmire3.to_physical(values, "m")`, `to_model`, `erodibility_units(m, d)`, `estimate_dt(units="kyr")` |
| — | **Map projections** (`quagmire3.mesh.geo`, pyproj): `transform_crs`, `utm_crs` (UTM / MGA), `equal_area_crs`, `scale_factors`, `sample_lonlat_grid`, `sample_raster`, `node_lonlat`, `stream_segments`, `write_streams_geojson` |
| `mesh.bmask` for lakes / lagoons | `Quagmire(..., outflow_mask=m)` or `sp.set_outflow_mask(m)`: interior outflow sinks (lagoons, lakes) where rivers end |
| `uphill_propagation(outflows, ids)` for catchments | `sp.catchments(include_low_points=False)`, or `sp.uphill_propagation(points, values)` |
| k3d / lavavu views | `quagmire3.plot_fields(sp, {title: field})` (matplotlib) |
| `quagmire.function` lazy functions, `fn.evaluate(mesh)` | sympy expressions of MeshVariables, `uw.function.evaluate` |
| `equation_systems.DiffusionEquation` | `quagmire3.HillslopeDiffusion(sp, diffusivity, law=...)`: a `uw.systems.Diffusion` on `sp.topography` |
| `equation_systems.ErosionDepositionEquation` (nodal slope) | `quagmire3.ErosionDeposition(..., slope="downstream")`; `slope="nodal"` for Quagmire's |
| goSPL / Husson et al. (2022) $\epsilon P^d (PA)^m S^n$, `G` | `quagmire3.ErosionDepositionPrecipitation` |
| `with mesh.deform_topography(): diffusion` | `hillslope.solve(dt)`, or `sp.diffuse(solver, dt)` for a solver of your own |
| `quagmire.scaling` | `uw.scaling` |
| mesh/field HDF5 save | `mesh.write_timestep(...)` |

Changes from Quagmire's `surfaceprocessing.py` (now `src/quagmire3/flow.py`): `_init_model()` runs in the constructor (you no longer call it
yourself); `sp._mesh.data` → `mesh.X.coords` / `sp.topography.coords`; `sp._ltri` → `sp.simplices`;
`sp._area` → `sp.nodal_area`; `sp.solver_slope` runs automatically on every topography change.

Not ported: `PixMesh`, `sTriMesh` (spherical surface), most of `meshtools`, `tools.io` / `cloud`, `generate_xdmf`,
`build_cumulative_downhill_matrix` and `backfill_points` (their Quagmire versions do not run).

## How it works

The node graph lives on a clone of `mesh.dm` with its own P1 section. In parallel that clone gets one layer of
cell overlap so that every owned node sees all its neighbours, as Quagmire's own DMs did. Results are copied between that graph and the P1 MeshVariables by matching node coordinates.

**Downhill matrix and smoothing.** These are Quagmire's code: each node sends its water to `downhill_neighbours`
receivers, with weights $\propto S^{1/2}$. Ghost rows are dropped through the row local-to-global map, because
current PETSc no longer marks ghosts with negative indices.

**Upstream integrals.** They solve $(\mathbf I - \mathbf D)\mathbf a = \mathbf v$ with a PETSc KSP:

- Richardson with block Jacobi; options prefix `quagmire3_flow_`. `flow_pc="auto"` (default): on one rank each block
  is solved exactly by a sweep in flow order (hybrid IDA, `src/quagmire3/flow.py`), so the KSP takes one iteration; on
  several ranks ILU(0), whose compiled iterations are cheaper when partition crossings set the count.
- $\mathbf D^T$ and $\mathbf I - \mathbf D^T$ are assembled from CSR with the network; $\mathbf D$ and
  $\mathbf I - \mathbf D$ are their transposes. When the receivers have not changed, the values are updated in place.
- Each quantity is warm-started from its previous solution. Warm-start keys are the same on every rank.
- The solve falls back to Quagmire's cascade if it does not converge.
- `sp.flow_stats` counts solves, iterations and fallbacks.

The method is IDA (Richardson et al. 2014); see `docs/IDA_vs_Quagmire.md`.

## Benchmarks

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

## Verification

**Running the tests.** `scripts/test.sh --p 2` runs every test file in its own process, then again on
2 ranks, as underworld3's `scripts/test.sh` does; GitHub Actions runs the same on every pull request.

**Latest run (2026-12-22, after the depression, flat, breaching, units and projection work):** `pytest tests/`
passes 144 tests in serial (without `test_coupling.py` and the `underworld3.coupling.lem` import check, which
need an underworld3 that has the LEM coupling); `test_flow.py` and `test_units_geo.py` also pass on 2 ranks.
Run against an underworld3 with the units system (feature branch), not the development build itself.

**Current (2026-12-17, `src/quagmire3` layout).** Against underworld3 `jcgraciosa/underworld3@feature/surface-coupling`
(commit 71a5024c): `pytest tests/` passes 94 tests in serial; on 2 ranks 90 pass and 4 are skipped (serial-only
or launching their own MPI runs).

The checks below were first run against underworld3 `development` (commit fc67b65, 2026-10-29) with conda-forge PETSc 3.25.

**Tests** (`pytest tests/`, also `mpiexec -n 2`): 57 pass in serial, and 53 pass plus 4 serial-only skips on
2 ranks (2026-11-18, with the new defaults; including the coupling and benchmark tests). Each test checks a
closed-form or conservation baseline:

- nodal areas sum to the polygon area and match `ntriw`;
- the node graph is exactly the cell edge set;
- on a tilted plane all upstream area leaves through the low edge (N = 1, 2, 3);
- in a bowl all area drains to the single pit;
- upstream integrals are linear;
- RBF smoothing reproduces constants, and uphill smoothing preserves the mean;
- swamp fill removes every pit and never lowers the surface;
- least-cost depression routing leaves no pit, sends all area out and follows the bed of a dammed valley; an outflow mask is a sink;
- flat gradients gather the flow along the middle of an exactly flat floor; breaching cuts an embankment where the valley crosses it, within its depth limit;
- stream power matches the law computed by hand (both slopes), $P^d$ scaling, Yuan sediment conservation, wet-season scaling;
- coupling tests A–H: transfers, partition independence on 1, 2 and 4 ranks, volume budgets, sticky air and ALE;
- fast benchmark checks:
  - steepest receivers and the downstream slope on a plane;
  - the crater spill level;
  - the Yuan ratio $D/E = G/(1+G)$;
  - BDF2 order through `sp.diffuse`;
  - the kinematic wave;
  - drainage fractions;
  - the defaults;
  - KSP = cascade.

**Against the original Quagmire.** Both codes were run on the same points, and the triangulation was identical.

- With the same neighbour graph, upstream area, upstream integrals and the smoothing operators agree to 1e-7
  relative. The only remaining difference is Quagmire's float32 coordinates.
- This comparison was made with Quagmire's rules, `neighbour_rule="height"`.
- The KSP flow solver reproduces the cascade to 1e-11 or better (P1).

**Parallel.** Upstream area and upstream integrals on 2 and 3 ranks match serial to 1e-16. RBF smoothing
differs by about 5e-6, because the 25-point cloud is cut at partition seams. Quagmire has the same limitation.

## Findings in the original Quagmire

1. **Wrong neighbours on boundary nodes.** `TriMesh.construct_natural_neighbour_cloud` builds the wrong
   neighbour list for every convex-hull node. It pairs consecutive entries of stripy's `lst`, and on the hull
   the wrap-around pair is not an edge. Each hull node gains a spurious neighbour two nodes along the boundary
   and loses its true boundary neighbour. In the Ex2 test (R = 5) this moved the outflow from 10 nodes to 22
   and changed the maximum upstream area by 27–55% (N = 1–3). `quagmire3` reads the true edges from the plex.
2. **Fixed in the port:**
   - `cumulative_flow` never stops on an all-zero input (`<` tolerance 0).
   - `low_points_local_flood_fill` uses an undefined `i`.
   - Patch fill divides by zero when there are no pits.
   - `_uphill_smoothing` returns a PETSc Vec in serial.
   - `ErosionDepositionEquation.time_integration` calls `erosion_deposition_local_equilibrium()` without its
     efficiency, and does not rebuild the network at the half step.
   - `low_points_swamp_fill` starts the fill heights at 0 and takes `max(height, fill)`, which lifts every
     node below 0 (the whole sea) to 0. With a sea level (`base_level`) below 0 the lifted sea then stops
     being an outflow, and the filling never converges (W1b stalled at 55 pits). `quagmire3` starts from
     `-inf`.
3. **Ported unchanged, check before use** (marked `TODO(DESIGN)` where relevant):
   - The local-equilibrium law sets the deposition *rate* to `∫up ε dA`, which is a rate times an area, so the
     scheme is not mass conserving.
   - The transport-limited law has no test or example in Quagmire.
4. **Found with the benchmarks** (now changed by default; see above):
   - Lowest-neighbour receivers make flow paths zig-zag on unstructured meshes and spiral on ring meshes, which
     moves divides. The steepest rule cuts catchment misclassification by about 3× (B3, B1.2, B5).
   - Explicit stream power with the centred nodal slope is unstable at every Courant number on a jittered mesh
     (B5).
   - The cascade needs one mat-vec per hop of the longest river; a preconditioned solve needs far fewer (P1).

## Notes

- **One `Quagmire` per mesh.** Its variables (`h`, `slope`, ...) are named per mesh, so for two surfaces use
  two meshes (see Ex3).
- **Mesh types.** Works on 2D triangle and quad meshes, and on 2-manifolds in 3-D (see below). On quads the
  neighbours are the 4 edge neighbours, without diagonals.
- **Two slopes.** `sp.slope` (below) is the best estimate of $|\nabla h|$, for maps and diagnostics.
  `sp.downstream_slope()` is the upwind bed slope that stream power uses by default. It is a few percent below
  $|\nabla h|$, but stable in explicit time steps (B5).
- **Slope.** By default `sp.slope` is the length of the area-weighted average of the cell gradients at each
  node (a lumped L2 projection, no solve), as Quagmire's nodal gradient. `Quagmire(..., slope_method="projection")`
  keeps the consistent L2 projection with `uw.systems.Projection`, which costs one linear solve per topography
  change (over a minute per change on a 100 000-node mesh, which made the pit-filling loops impractical).
- **Expressions at the nodes.** `upstream_integral`, `set_topography`, ... evaluate a sympy expression of the
  coordinates and P1 scalar variables by lambdifying it over the nodal arrays (no JIT, no point location); any
  other expression goes through `uw.function.evaluate`.
- **underworld3 issues met** (worked around in `quagmire3`, marked `TODO(BUG)`):
  - fixed in underworld3 since: reloading a surface in 3-D, reading a field on it, its XDMF cell type and the
    hole along the gmsh seam of `extract_surface`. `quagmire3.load_surface_mesh`, `read_surface_field`,
    `write_surface_timestep`, `fix_manifold_xdmf` and `extract_surface` are deprecated aliases now;
  - `uw.systems.Diffusion.solve` starts from the solution it stored after its previous solve, not from the
    current values of its unknown, so changes made in between are lost → `sp.diffuse(solver, dt)`, which
    shifts all history levels by the external change (so BDF2 keeps its order); `order=1` is backward Euler
    whatever `theta` is;
  - `write_timestep` keeps an existing `<name>.mesh.00000.h5` unless `meshUpdates=True`, so a re-run at a new
    resolution pairs new fields with the old mesh (the examples pass `meshUpdates=True`);
  - on surfaces in 3-D, PETSc's `DMPlexComputeGeometryFVM` may print "Direction for face ... could not be
    fixed" while the mesh is built. The message is harmless (it orients edges using two of the three
    coordinates); `quagmire3.icosahedral_points` rotates its points so it does not appear there.

## Manifold (curved-surface) meshes

`Quagmire` accepts any mesh with topological dimension 2, including a surface embedded in 3-D (`cdim = 3`):
`uw.meshing.SphericalManifold`, or the surface of a volume mesh from `shell.extract_surface("Upper")`.

- **Geometry.** The node graph, nodal areas and routing come from the plex as before. Distances between
  neighbours are chord lengths in 3-D. `sp.slope` is the surface gradient: on a manifold UW3's gradient has
  `cdim` components tangent to the surface, so the nodal gradient (and the optional projection) is tangent too.
- **Sea level instead of a boundary.** A closed surface has no boundary. `base_level` makes every node at or
  below it a sink: water stops there, `sp.mask` is 0 (no erosion), and low points are counted only above it.
  It is re-applied after every topography change, so the coastline moves with the surface. It also works on
  flat meshes.
- **Surfaces from `extract_surface`.** These inherit the parent's boundary label on their cells. `quagmire3` counts
  only the surface's own edges as boundary, so a closed shell surface has none.
- **Diffusion.** `uw.systems.Diffusion` on `sp.topography` is Laplace–Beltrami diffusion on the manifold. On
  the unit sphere, z decays as exp(−2κt) (checked here: 0.9803 against 0.9802 after one step).
- **Real topography.** `quagmire3.sample_global_raster(path, lon, lat, resolution)` averages a global GeoTIFF (e.g. ETOPO1) to about the mesh spacing with `rasterio` and interpolates it at the nodes; `quagmire3.lonlat(coords)` gives node longitudes and latitudes.
- **3-D views.** `plot_globe(sp, field, exaggeration=...)` draws a field on the globe with pyvista and smooth shading; `surface_to_pyvista(sp, fields).save("earth.vtp")` writes a file ParaView shows smoothly.
- **Maps.** `plot_global_fields` draws cartopy maps (Robinson by default, coastlines, graticule). `plot_fields` draws a plain longitude–latitude map (`quagmire3.map_coordinates`).
  Triangles crossing the 180° meridian and some around the poles are left out.
- **Tests:**
  - nodal areas equal the summed cell areas;
  - `h = z` with sea level 0 drains all area into the southern sea with no land pits;
  - the slope matches |∇ₛz| = sin θ to O(h);
  - an extracted shell surface has no boundary nodes.

  The same tests pass on 2 ranks.
- **Open items.**
  - Hybrid IDA's reduced boundary system: the flow-ordered local solve is in (one KSP iteration on one rank), but in parallel the iterations are still set by how often rivers cross partition cuts.
  - The KSP for the Yuan sediment-flux sweep.
  - Building very large point-cloud surfaces in parallel is slow: 258k nodes take more than 5 min on 2 ranks (P1).
- **Not done.** Ocean physics, and deposition in the sea: water and sediment simply stop at the coast.
- **stripy with NumPy 2.** The PyPI `stripy==2.3.3` sdist still fails with
  `numpy.core.multiarray failed to import`, even when rebuilt from source. The GitHub version (2.3.4,
  `pip install --no-build-isolation git+https://github.com/underworldcode/stripy`) builds and runs on
  NumPy 2. `quagmire3` itself does not need stripy.
