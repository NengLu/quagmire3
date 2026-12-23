# uwsp removed: everything is quagmire3 (2026-12-17, second change of the day)

This follows `2026-12-17-quagmire3_restructure.md`. That change kept `uwsp` as a deprecated alias; this one
removes it. Imports, folders, file names, text, labels and the PETSc option prefix now all say `quagmire3`.
No code logic changed.

## underworld3 (`~/env/uw3coupling`, branch `feature/surface-coupling`)

The surface-coupling backend `src/underworld3/coupling/surface/backends/uwsp.py` now imports quagmire3:

- `from uwsp import ErosionDepositionPrecipitation, Quagmire` → `from quagmire3 import ...`;
- `available()` looks for `quagmire3` (`importlib.util.find_spec("quagmire3")`) and says how to install it;
- docstrings refer to `quagmire3.Quagmire` / `quagmire3.ErosionDepositionPrecipitation`.

**Only the source file is patched.** The installed copy is
`.pixi/envs/dev/lib/python3.12/site-packages/underworld3/coupling/surface/backends/uwsp.py`, and the remote
tools may not write into `.pixi`. Until it is updated, the coupling looks for `uwsp` and fails. Either rebuild
(`./uw build`) or copy the one file:

```bash
cd ~/env/uw3coupling
cp src/underworld3/coupling/surface/backends/uwsp.py \
   .pixi/envs/dev/lib/python3.12/site-packages/underworld3/coupling/surface/backends/uwsp.py
``` The backend's own names are underworld3's API and were **not** changed: the module
`backends/uwsp.py`, the key `"uwsp"` and the class `UwspSurface`. Rename them in underworld3 if you want to.

## This repository

- **Alias removed.** `src/uwsp/` is no longer packaged (`pyproject.toml` includes only `quagmire3*`).
  `import uwsp` now fails.
- **Renamed files** (new path → old path):

  | New | Old |
  |---|---|
  | `tests/test_flow_routing.py` | `tests/test_uwsp_flow_routing.py` |
  | `tests/test_precipitation.py` | `tests/test_uwsp_precipitation.py` |
  | `tests/test_rebuild.py` | `tests/test_uwsp_rebuild.py` |
  | `tests/test_meshing_aliases.py` | `tests/test_uwsp_meshing_aliases.py` |
  | `tests/test_analysis.py` | `tests/test_qixiang.py` |
  | `docs/quagmire3_summary.md` | `docs/uwsp_summary.md` |

- **Text and identifiers.** Every `uwsp` in `src/`, `tests/`, `examples/` (scripts, notebook cells,
  READMEs), `docs/` and `README.md` became `quagmire3`. That covers:
  - prose and figure/table labels ("quagmire3 vs goSPL");
  - helper names (`nm_utils.uwsp_on_points` → `quagmire3_on_points`, `run_uwsp` → `run_quagmire3`, ...);
  - the coupling alias's status key (`available_surface_models()` returns `"quagmire3"`);
  - links to the renamed files.

  Kept:
  - `uwspcm`, the repository folder name;
  - underworld3's `backends.uwsp` / `UwspSurface` (and `quagmire3.coupling.UwspSurface`, its alias);
  - a few "formerly `uwsp`" notes;
  - `locallog/`, which is history.
- **PETSc options prefix.** `uwsp_flow_` / `uwsp_flow_up_` → `quagmire3_flow_` / `quagmire3_flow_up_`. Change
  any `-uwsp_flow_...` options you set.
- **Notebook outputs** were not re-run, so figures saved in them may still show "uwsp" labels until the
  notebooks are run again.

## Leftovers to delete

I can't delete files from this session. Each of these now does nothing, or says it moved:

- the old modules raise `ImportError: uwsp was renamed quagmire3`;
- the old test files skip themselves;
- the old summary page points to the new one.

```bash
cd "$HOME/env/Claude outputs/coupling/uwspcm"
rm -rf uwsp src/uwsp
rm tests/test_uwsp_flow_routing.py tests/test_uwsp_precipitation.py tests/test_uwsp_rebuild.py \
   tests/test_uwsp_meshing_aliases.py tests/test_qixiang.py docs/uwsp_summary.md
find . -name __pycache__ -prune -exec rm -rf {} +
```

Then reinstall inside `./uw shell`:

```bash
pip uninstall -y uwsp quagmire3
pip install --no-build-isolation --no-deps -e .
```

## Checks

| Check | Result |
|---|---|
| `import uwsp` | `ModuleNotFoundError` (nothing provides it) |
| underworld3 backend `available()` | `(True, 'quagmire3 from .../src/quagmire3/__init__.py')` |
| `pytest tests/` serial | 94 passed |
| `mpiexec -n 2 pytest tests/` | 90 passed, 4 skipped |
| every quagmire3 import in 87 example/test files; pyflakes on scripts and notebook cells | resolve; no undefined `quagmire3`/`uwsp` names |
