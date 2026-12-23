# quagmire3: Quagmire surface processes on underworld3

`quagmire3` rebuilds Quagmire's flow-routing surface on underworld3 meshes and adds:

- surface-process equations;
- geomorphic analysis;
- coupling to underworld3 tectonics.

It runs in serial and in parallel, on flat meshes and on spheres. The package was called `uwsp` until
2026-12-17.

## Installation

quagmire3 is pure Python and installs into the environment of an underworld3 build:

```bash
cd quagmire3
./install.sh --uw ~/env/uw3coupling      # or, inside `./uw shell`: ./install.sh
```

| Option | |
|---|---|
| `--uw DIR` | the underworld3 folder with the `./uw` script (or set `UW3_DIR`) |
| `--extras plotting,dem,analysis,geo` | optional packages: matplotlib/cartopy/pyvista, rasterio, h5py/pandas, pyproj |
| `--test`, `--test-all` | run the quick tests, or the whole suite, afterwards |
| `--uninstall` | remove quagmire3 |

**What the script does.** It installs in editable mode, so changes in `src/` need no reinstall. It uses
`--no-deps`, so the environment's NumPy, PETSc and mpi4py stay as they are.

**What underworld3 needs.** The compiled plex helpers, which are on underworld3's `development` branch.
`quagmire3.coupling` also needs `underworld3.coupling.lem`, from branch `feature/surface-coupling` of
`jcgraciosa/underworld3`.

**Other LEMs.** `./install_backends.sh --uw ~/env/uw3coupling` adds goSPL, Landlab and fastscapelib, which the
coupling and `examples/4_LEM_Comparison` use. See [the user guide](docs/User_guide.md#other-surface-process-backends-gospl-landlab-fastscapelib).

## Quick start

```python
import sympy, underworld3 as uw
from quagmire3 import Quagmire, ErosionDepositionPrecipitation, HillslopeDiffusion

mesh = uw.meshing.Annulus(radiusOuter=7.0, radiusInner=0.0, cellSize=0.2)
sp = Quagmire(mesh, downhill_neighbours=2)                 # the surface, its rivers and catchments

x, y = mesh.X
sp.set_topography(sympy.exp(-0.025 * (x**2 + y**2) ** 2) + 0.5 * (1 - 0.2 * sympy.sqrt(x**2 + y**2)))

rivers = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=0.5, n=1.0, d=0.0, erodibility=1.0e-3, G=1.0)
creep = HillslopeDiffusion(sp, diffusivity=1.0e-3)
for step in range(10):
    dt = min(0.5 * rivers.estimate_dt(), creep.estimate_dt())
    rivers.solve(timestep=dt)                              # uplift - erosion + deposition
    creep.solve(timestep=dt)                               # hillslope diffusion
```

Every dimensional argument also takes a physical quantity, e.g. `uw.quantity(1, "mm/yr")`.

To get the original Quagmire's choices back:

```python
Quagmire(mesh, neighbour_rule="height", flow_solver="cascade")
ErosionDepositionPrecipitation(sp, ..., slope="nodal")
```

## The package

| Step | Module | Main names |
|---|---|---|
| units | `quagmire3.units` | `to_model`, `to_physical`, `erodibility_units` |
| 1. surface | `quagmire3.mesh` | `DelaunayMesh`, `SphericalDelaunayMesh`, `read_geotiff`, `sample_global_raster`, map projections (`transform_crs`, `utm_crs`) |
| 2. rivers | `quagmire3.flow` | `Quagmire`: routing, upstream integrals, pit filling, depression routing, breaching, outflow masks, catchments, smoothing |
| 3. processes | `quagmire3.systems` | `ErosionDeposition`, `ErosionDepositionPrecipitation`, `HillslopeDiffusion` |
| 4. tectonics | `quagmire3.coupling` | deprecated aliases of `underworld3.coupling.lem` |
| 5. analysis | `quagmire3.analysis`, `quagmire3.vis` | `ModelOutput`, `RiverNetwork` (χ, ksn), `Basins`, `SedimentBudget`; maps and profiles |

The main names can also be imported from the top level: `from quagmire3 import Quagmire, HillslopeDiffusion, ...`.

**Beyond Quagmire:**

- physical units and map projections;
- depressions routed along the real bed rather than filled, with flat gradients, breaching of embankments,
  and lagoons as outflows;
- precipitation-driven erosion with deposition;
- slope-dependent creep;
- spherical surfaces;
- coupling to tectonics;
- geomorphic analysis.

**Defaults that differ from Quagmire,** chosen from the benchmarks:

- steepest-descent receivers;
- an upwind bed slope in stream power;
- a PETSc (IDA-style) solve for upstream integrals.

## Examples

Each folder has a README with one or two figures per example. [`examples/README.md`](examples/README.md) is
the index, with runtimes and test tiers.

| Folder | Contents |
|---|---|
| [`1_Tutorials/`](examples/1_Tutorials/README.md) | T1 meshes, T2 flow, T3 surface processes, T4 coupling, T5 analysis |
| [`2_Benchmarks_Analytic/`](examples/2_Benchmarks_Analytic/README.md) | B1–B5: against closed-form answers |
| [`3_Benchmarks_Numerical/`](examples/3_Benchmarks_Numerical/README.md) | N1–N5: steady states, convergence, conservation, parallel, restart |
| [`4_LEM_Comparison/`](examples/4_LEM_Comparison/README.md) | C1–C7: against FastScape, Landlab, goSPL |
| [`5_WorkedExamples/`](examples/5_WorkedExamples/README.md) | W1–W7: real regions and DEMs |
| [`6_Performance/`](examples/6_Performance/README.md) | P1–P3: timing and scaling |
| [`WIP/`](examples/WIP/README.md) | work in progress |
| [`data/`](examples/data/README.md) | shared DEMs and rasters (not in git) |

## Documentation

| | |
|---|---|
| [`docs/User_guide.md`](docs/User_guide.md) | the details: design, depressions, units, projections, Quagmire → quagmire3 names, how it works, spheres, verification, notes |
| [`docs/quagmire3_summary.md`](docs/quagmire3_summary.md) | an overview with figures |
| [`docs/Depressions_flats_breaching.md`](docs/Depressions_flats_breaching.md) | depression routing, flat gradients, breaching, outflow masks |
| [`docs/Slope_rules_analysis.md`](docs/Slope_rules_analysis.md) | why steepest receivers and the downstream slope |
| [`docs/IDA_vs_Quagmire.md`](docs/IDA_vs_Quagmire.md), [`docs/Flow_solver_KSP_vs_cascade.md`](docs/Flow_solver_KSP_vs_cascade.md) | the flow solver |
| [`docs/coupling/`](docs/coupling/Coupling_figures.md) | coupling figures |
| `locallog/` | a dated summary of each set of changes (`YYYY-MM-DD-name.md`) |

## Tests

```bash
pytest tests/                 # or: scripts/test.sh --p 2   (each file on its own, then on 2 ranks)
```

There is one test file per step: import, mesh, flow, units and projections, surface processes, analysis,
coupling, parallel and benchmarks. GitHub Actions runs `scripts/test.sh` on every pull request.

## Layout

```
quagmire3/
├── src/quagmire3/     units.py, mesh/, flow.py, systems/, coupling/, analysis/, vis/
├── examples/          see examples/README.md
├── docs/              user guide and background notes
├── tests/             pytest suite
├── scripts/test.sh    test runner (also used by CI)
├── install.sh         installs quagmire3 into an underworld3 environment
└── install_backends.sh  installs goSPL, Landlab, fastscapelib
```
