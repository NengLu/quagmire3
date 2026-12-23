# examples/ restructured; numerical benchmarks N1–N5; figures/ in every folder (2026-12-23)

## New layout

```
examples/
├── README.md                  index: every example, what it checks, runtime, proposed test tier
├── 1_Tutorials/               T  (README maps the old Ex* names)
│   ├── T1_Meshes/                 T1.1–T1.7
│   ├── T2_Flow/                   T2.1–T2.3
│   ├── T3_SurfaceProcesses/       T3.1–T3.6
│   ├── T4_Coupling/               T4.1–T4.2
│   └── T5_Analysis/               T5.1–T5.5
├── 2_Benchmarks_Analytic/     B1, B1.2, B2–B5 (+ benchmark_utils.py)
├── 3_Benchmarks_Numerical/    N1–N5 (new; + numerical_utils.py, n4_parallel_case.py)
├── 4_LEM_Comparison/          C1–C7 (+ nm_utils.py, LEM_comparison.md)
├── 5_WorkedExamples/          W1–W7
├── 6_Performance/             P1–P3
├── WIP/
└── data/                      shared inputs (README.md; large files ignored by git)
```

Every folder has a `figures/` subfolder and a README with a gallery of one or two typical figures per example.

## Renames

| Was | Now |
|---|---|
| `Tutorial/Ex2, Ex3, Ex5, Ex10, Ex11, Ex12, Ex15` | `1_Tutorials/T1_Meshes/T1.1 … T1.7` |
| `Tutorial/Ex4, Ex6, Ex13` | `1_Tutorials/T2_Flow/T2.1 … T2.3` |
| `Tutorial/Ex7a, Ex7b, Ex8a, Ex8b, Ex9, Ex14` | `1_Tutorials/T3_SurfaceProcesses/T3.1 … T3.6` |
| `Coupling/Ex1, Ex2` | `1_Tutorials/T4_Coupling/T4.1, T4.2` |
| `Tutorial_analysistools/A0–A4` (`figures_analysis/A*_…`, `output_A0/`) | `1_Tutorials/T5_Analysis/T5.1–T5.5` (`figures/T5.*_…`, `output_T5/`) |
| `Benchmarks/B1–B5` (`figures_benchmarks/`) | `2_Benchmarks_Analytic/` (`figures/`) |
| `Benchmarks/B6, B7` | `6_Performance/P1-FlowSolver, P2-RebuildCost` |
| `Scaling/quagmire-scaling.py, run_quagmire_scaling.sh, fig_quagmire.py` | `6_Performance/P3-Scaling.py, P3-run_scaling.sh, P3-plot_scaling.py` |
| `Benchmarks_NM/NM1–NM7` (`figures_nm/`) | `4_LEM_Comparison/C1–C7` (`figures/`) |
| `WorkedExamples/WEx*` (PNGs beside the notebooks) | `5_WorkedExamples/W*` (`figures/W*`; `savefig("figures/…")`) |
| `WorkedExamples/WEx1-ETOPO1-quagmire.tif` | `data/W1-ETOPO1-quagmire.tif` (W1 writes and reads it via `data_dir`) |

Paths fixed in the moved files:

- `sys.path` to `src/` by depth: `../../../src` in the tutorials.
- Data paths: `../data/` (W, WIP) or `../../data/` (T) now mean `examples/data/`. Before, they meant `quagmire3/data/`.
- `nm_utils.py` imports `../2_Benchmarks_Analytic`; P1 and P2 add it to `sys.path`.
- T3.4 saves to `figures/T3.4_*`.
- References updated in README.md, docs/*.md, the docstrings in src/ (flow.py, fluvial.py, hillslope.py), tests/test_coupling.py and the example READMEs. locallog/ is unchanged (history).

**Notebook outputs were not touched.** A first pass of the renaming ran over whole `.ipynb` files. Token
replacements such as `B6 → P1` and `A0 → T5.1` then hit the base64 of embedded images. A check found this:
dozens of the 121 images could not be decoded. Every notebook was rebuilt from its original, with the renaming
applied to cell sources only. All 121 images decode again.

## Group 2: numerical benchmarks (all PASS)

| | Checks | Result |
|---|---|---|
| N1 | steady state of uplift + stream power for n = 2/3, 1, 3/2, 2 (m/n = 1/2): $KA^mS^n = U$ at every node | max residual 9.9e-5 (= stopping tolerance) |
| N2 | hillslope diffusion vs $\cos\pi x\cos 2\pi y\,e^{-5\pi^2\kappa t}$ | space 2.06; time 0.99 (order=1), 2.06 (order=2) |
| N3 | sediment budget with G = 1 over 1000 steps; hillslope volume | 4.2e-14 per step; 1.8e-11 at tol 1e-8 (3.8e-6 at 1e-4) |
| N4 | 1, 2, 4 ranks (mpirun from the notebook) | 3e-10 at hillslope tol 1e-10; O(1) at 1e-4 |
| N5 | restart via write_timestep / read_timestep | 1.8e-14 (order=1); 5e-2 (order=2, history not written) |

Findings:

1. underworld3's `Diffusion` ignores `theta`: `order=1` is backward Euler. `HillslopeDiffusion(theta=0.5)`
   is first order. Use `order=2` for second order.
2. This repo's `HillslopeDiffusion` uses underworld3's default tolerance (1e-4). The `tolerance=1e-8` default
   of gitquagmire3 (locallog `hillslope_tolerance_2026-12-23.md`) is not in this copy. At 1e-4 the creep step
   is partition dependent (1e-6) and the network amplifies it.
3. A BDF2 restart needs the previous step.
4. For n > 1 the explicit step must be divided by n; `estimate_dt()` does not do it.

## Figures

- Tutorials, W and WIP: one or two images taken from the saved notebook outputs (`T1.1_1.png`, …).
- T4: the coupling design figures from `docs/coupling/`.
- T5, B, C, P, W1–W4: their existing saved figures.
- N: new.

## Not done

- The old folders on the device: `examples/Tutorial/`, `Tutorial_analysistools/` (with `output_A0/`),
  `Coupling/`, `Benchmarks/`, `Benchmarks_NM/`, `WorkedExamples/` and `Scaling/` still exist. Delete them
  once the new folders are checked.
- No notebook was re-executed except N1–N5. B2 was run once from its new folder as a path check.
- Runtimes in examples/README.md: from the existing READMEs (B, C, P, W) and from these runs (N). The
  tutorials are not timed.
