# uwsp: modules renamed, `SurfaceProcesses` removed (2026-12-15)

## What changed

| Before | After |
|---|---|
| `uwsp/surfaceprocessing.py` (`SurfaceProcesses`, `Quagmire`) | `uwsp/quagmire.py` (`Quagmire`) |
| `uwsp/erosion_deposition.py` (`ErosionDeposition`) | `uwsp/sp_equation.py` |
| `uwsp/erosion_deposition_precipitation.py` (`ErosionDepositionPrecipitation`) | `uwsp/sp_equation.py` |
| `class SurfaceProcesses(abc.ABC)`, base class of `Quagmire` | removed: `Quagmire` is a plain class |

**Class names are unchanged.** `Quagmire`, `ErosionDeposition` and `ErosionDepositionPrecipitation` keep their names, arguments and behaviour. `from uwsp import Quagmire, ErosionDeposition, ErosionDepositionPrecipitation` works as before.

## Details

**`quagmire.py`** is `surfaceprocessing.py` with only these changes:

- the module docstring's first line;
- `import abc` removed;
- `class SurfaceProcesses` removed, so `class Quagmire(SurfaceProcesses)` becomes `class Quagmire`;
- `super().__init__(mesh)` becomes `self._mesh = mesh`;
- the `mesh` property moved from the base class into `Quagmire`.

`_init_model()` stays as a normal method, called by the constructor as before.

**`sp_equation.py`** holds both erosion models:

- One module docstring with two sections: the stream-power model (Quagmire) and the precipitation model (goSPL; Husson et al. 2022).
- One import block: `itertools`, `numpy`, `sympy`, `PETSc`, `underworld3`.
- `ErosionDeposition`, then `ErosionDepositionPrecipitation(ErosionDeposition)`. Both class bodies are identical to the old files, checked by comparing their syntax trees.

**`__init__.py`**

- imports from `.quagmire` and `.sp_equation`;
- `"SurfaceProcesses"` removed from `__all__`;
- the module docstring names the new modules.

**Old module names kept as deprecated aliases.** `surfaceprocessing.py`, `erosion_deposition.py` and `erosion_deposition_precipitation.py` are now three-line modules that warn and re-export from the new ones. Code that imports the old paths therefore keeps working, for example `from uwsp.surfaceprocessing import Quagmire`, or anything in underworld3's surface backend that uses them. They can be deleted once nothing imports them.

## Files changed

| File | Change |
|---|---|
| `uwsp/quagmire.py` | new (from `surfaceprocessing.py`) |
| `uwsp/sp_equation.py` | new (merge of the two erosion modules) |
| `uwsp/__init__.py` | imports, `__all__`, docstring |
| `uwsp/surfaceprocessing.py`, `uwsp/erosion_deposition.py`, `uwsp/erosion_deposition_precipitation.py` | replaced by deprecated aliases |
| `README.md` | package tree; the intro sentence about `SurfaceProcesses`; the `_topology.py` line (its tables are now underworld3's `MeshTopology`) |
| `docs/Flow_solver_KSP_vs_cascade.md` | source reference `uwsp/surfaceprocessing.py` becomes `uwsp/quagmire.py` |

## Examples and tests

I searched every file in `examples/`, `tests/` and `docs/` (`.py`, `.ipynb`, `.md`) for `surfaceprocessing`, `erosion_deposition` / `erosion_deposition_precipitation` (as module names) and `SurfaceProcesses`.

- **No example or test imports the old modules or the base class.** All of them use `from uwsp import ...`, which is unchanged, so no example or test needed editing.
- Names that only look similar were left alone:
  - `B4-SurfaceProcesses.py` is a benchmark file name;
  - `Ex3_uw3_SurfaceProcesses` is a notebook name;
  - `erosion_deposition` in `WEx7-Diffusion.ipynb` and `NM5_erosion_deposition.png` are a variable and a figure name.

## Checks

- `pyflakes` on the new and changed modules shows no undefined names.
- The diff of `quagmire.py` against the old `surfaceprocessing.py` is only the lines listed above.
- **Tests not run.** The underworld3 in the cloud workspace has no `MeshTopology`, which `import uwsp` now requires. Run `pytest tests/` locally to confirm.
- **One thing to check.** Any external code that used `isinstance(x, uwsp.surfaceprocessing.SurfaceProcesses)` or subclassed it, for example in underworld3's surface coupling backend, needs updating, since that class no longer exists.
