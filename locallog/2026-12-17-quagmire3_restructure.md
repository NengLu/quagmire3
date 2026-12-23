# uwsp → quagmire3: package restructured by model step (2026-12-17)

The package `uwsp` is now `quagmire3`, in a `src/` layout, with one subpackage per step of a model. Nothing in
the algorithms changed: the code was moved, not rewritten, and the one new piece is `systems/hillslope.py`.
Tested against underworld3 `jcgraciosa/underworld3@feature/surface-coupling` (commit 71a5024c).

## New layout

```
src/quagmire3/
├── __init__.py       # re-exports the main names; checks underworld3 has MeshTopology
├── mesh/             # 1. build the surface
│   ├── meshing.py    #    (was uwsp/meshing.py)
│   └── dem.py        #    (was uwsp/dem.py)
├── flow.py           # 2. rivers (was uwsp/quagmire.py + _flowpc.py + _topology.py, merged)
├── systems/          # 3. surface-process equations
│   ├── fluvial.py    #    (was uwsp/sp_equation.py)
│   └── hillslope.py  #    NEW: HillslopeDiffusion
├── coupling/         # 4. aliases of underworld3.coupling.surface (was uwsp/coupling/)
├── analysis/         # 5a. (was uwsp/qixiang/: outputs, network, basins, sediment)
└── vis/              # 5b. all figures
    ├── maps.py       #    uwsp/plotting.py (fields) + qixiang maps (channels, chi/ksn, basins)
    ├── profiles.py   #    qixiang line plots (profiles, chi, slope–area, theta, hypsometry, budgets)
    └── globe.py      #    plot_globe, surface_to_pyvista (from uwsp/plotting.py)
src/uwsp/__init__.py  # the old name: a deprecated alias of quagmire3
```

## Where each name went

| Old | New |
|---|---|
| `uwsp.Quagmire` (`uwsp/quagmire.py`) | `quagmire3.Quagmire` (`quagmire3.flow`) |
| `uwsp._flowpc.FlowLevels`, `TopologicalBlockPC` | `quagmire3.flow.FlowLevels`, `TopologicalBlockPC` |
| `uwsp._topology.ntriw`, `natural_neighbour_table` | `quagmire3.flow.ntriw`, `natural_neighbour_table` (`quagmire3.ntriw`) |
| `uwsp.ErosionDeposition`, `ErosionDepositionPrecipitation` (`sp_equation`) | `quagmire3.systems.fluvial` (also `quagmire3.ErosionDeposition`, ...) |
| — | `quagmire3.systems.hillslope.HillslopeDiffusion` (`quagmire3.HillslopeDiffusion`) |
| `uwsp.meshing.*`, `uwsp.dem.*` | `quagmire3.mesh.meshing`, `quagmire3.mesh.dem` (also `quagmire3.mesh_from_points`, ...) |
| `uwsp.plotting.*` | `quagmire3.vis.maps` (`plot_fields`, `plot_global_fields`, `map_coordinates`, `to_points`, `global_descending`), `quagmire3.vis.globe` (`plot_globe`, `surface_to_pyvista`) |
| `uwsp.qixiang.ModelOutput`, `RiverNetwork`, `Basins`, `SedimentBudget`, ... | `quagmire3.analysis.*` |
| `uwsp.qixiang.plot_*` | `quagmire3.vis.*` (maps: `plot_map`, `plot_channels`, `plot_chi_map`, `plot_ksn_map`, `plot_basins`; profiles: `plot_profiles`, `plot_chi_profiles`, `plot_slope_area`, `plot_theta_sensitivity`, `plot_hypsometry`, `plot_sediment_budget`) |
| `uwsp.coupling.*` | `quagmire3.coupling.*` |

Every name is also exported at the top: `from quagmire3 import Quagmire, ErosionDepositionPrecipitation,
HillslopeDiffusion, RiverNetwork, Basins, plot_fields, plot_chi_map, ...`.

**The old names still work.** `src/uwsp/__init__.py` warns once (`DeprecationWarning`) and maps `uwsp`,
`uwsp.quagmire`, `uwsp._flowpc`, `uwsp._topology`, `uwsp.sp_equation`, `uwsp.meshing`, `uwsp.dem`,
`uwsp.plotting`, `uwsp.coupling` and `uwsp.qixiang` (with its submodules and plots) onto `quagmire3`.
underworld3's surface-coupling backend (`underworld3.coupling.surface.backends.uwsp`) does
`from uwsp import ErosionDepositionPrecipitation, Quagmire`, so this alias keeps the coupling working
(tested: `tests/test_coupling.py`, 22 pass). That backend could import `quagmire3` directly later.

**Kept as before.** The PETSc options prefix of the flow KSP stays `uwsp_flow_` / `uwsp_flow_up_`, so option
settings and `docs/Flow_solver_KSP_vs_cascade.md` stay valid. File names such as `docs/uwsp_summary.md` and
`tests/test_uwsp_*.py` were not renamed. The labels "uwsp" in benchmark figures and tables (NM1–NM7, B1–B7)
are names of the code in those comparisons, not imports, and were left.

## New: `quagmire3.systems.hillslope.HillslopeDiffusion`

Hillslope creep $\partial_t h = \nabla\cdot(\kappa(S)\nabla h)$ of `sp.topography`, a `uw.systems.Diffusion`
set up with one of these laws:

- `"linear"`: $\kappa = \kappa_0$;
- `"nonlinear"`: $\kappa_0 / (1 - (S/S_c)^2)$, with $(S/S_c)^2$ capped at `max_ratio` (Roering et al. 1999);
- `"threshold"`: $\kappa_0 + \tfrac12\kappa_1[1 + \tanh((S - S_c)/w)]$, the law of Tutorial Ex7a;
- `law=None` with any sympy expression.

The parameters are `uw.expression` (`hill.kappa_0.sym = ...`). `hill.solve(dt)` goes through `sp.diffuse`, so
the solver history follows external changes and the network is rebuilt. `hill.estimate_dt()` and
`hill.diffusivity()` are also provided; `diffusivity()` evaluates the law on the nodal slope `sp.slope`.

**Note on evaluating κ.** `uw.function.evaluate` of a nonlinear function of $\nabla h$ at the nodes is not
reliable: it oscillates, and gave negative κ in a test. That is why `diffusivity()` evaluates the law on
`sp.slope`. The solver is unaffected, because it evaluates the law at its quadrature points.

The examples still build `uw.systems.Diffusion` by hand (Ex7, Ex7a, Ex9, ...). `HillslopeDiffusion` gives the
same result as that (tested), so switching them over is optional.

## Changed files

- **Package.** `src/quagmire3/**` (new), `src/uwsp/__init__.py` (alias), `pyproject.toml`:
  - name `quagmire3`, version 0.2.0;
  - `packages.find where = ["src"]`, including `quagmire3*` and `uwsp`;
  - extra `analysis = [h5py, pandas]`.
- **Old top-level `uwsp/` folder.** Its files are replaced by short stubs that point to their new place; its
  `__init__.py` is the same alias as `src/uwsp`. **Delete this folder** (I can't delete files from this
  session). Until then it does no harm: tested by running the coupling tests from the repository root with it
  present.
- **Tests.**
  - All files: paths changed to `../src`, and `from uwsp import ...` to `from quagmire3 import ...`;
    `test_qixiang.py` uses `quagmire3.analysis`.
  - New: `tests/test_hillslope.py` (3 tests).
- **Examples.** 70 files: every `.py` and notebook that imported uwsp:
  - `sys.path.insert(0, "../..")` → `"../../src"`;
  - `from uwsp import ...` → `from quagmire3 import ...`;
  - `import uwsp` / `uwsp.f(...)` → `import quagmire3` / `quagmire3.f(...)`;
  - `uwsp.qixiang` → `quagmire3.analysis` and `quagmire3.vis`;
  - module paths in markdown cells.

  Notebook outputs were not re-run, except Tutorial_analysis A0–A4, which were regenerated from their `.py`
  files and executed.
- **Docs.**
  - `README.md`: new introduction with the step table and tree, installation (`pip install -e .` with `src/`),
    quick start with `HillslopeDiffusion`, the Quagmire → quagmire3 table, and the verification numbers;
    package name throughout.
  - Module paths in `examples/*/README.md`, `examples/Benchmarks_NM/LEM_comparison.md` and `docs/*.md`.
  - `examples/Tutorial_analysis/README.md` uses `analysis.` / `vis.`.

## Checks

| Check | Result |
|---|---|
| `pytest tests/` (serial) | 94 passed (91 before + 3 hillslope) |
| `mpiexec -n 2 pytest tests/` | 90 passed, 4 skipped (by design) |
| Tutorial_analysis A0–A4 re-executed | same results: ksn 100.00, best θ 0.50, knickpoint χ, mass balance 6e-16 |
| Tutorial Ex8, Ex9 executed | run |
| every `quagmire3` import and `quagmire3.<name>` used in 87 example/test files | resolves |
| `import uwsp`, `from uwsp import qixiang`, `uwsp.quagmire`, `uwsp.coupling` | work, with one deprecation warning |

## To do on your side

1. Delete the top-level `uwsp/` folder of the repository (and its `__pycache__`).
2. Reinstall inside `./uw shell`:
   ```bash
   pip uninstall -y uwsp
   cd "$HOME/env/Claude outputs/coupling/uwspcm"
   rm -rf build *.egg-info
   pip install --no-build-isolation --no-deps -e .
   ```
3. Optional:
   - rename `tests/test_uwsp_*.py` and `tests/test_qixiang.py`;
   - have underworld3's `backends/uwsp.py` import `quagmire3`;
   - switch the examples to `HillslopeDiffusion`.
