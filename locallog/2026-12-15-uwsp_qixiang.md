# uwsp.qixiang: geomorphic analysis tools (2026-12-15)

New subpackage `uwsp/qixiang/` and tutorials `examples/Tutorial_analysis/` (A0–A4), after
[UWG_QiXiang](https://github.com/NengLu/UWG_QiXiang) and [landspy](https://github.com/geolovic/landspy).
Tested against underworld3 `jcgraciosa/underworld3@feature/surface-coupling` (commit 71a5024c).

## New files

| File | Contents |
|---|---|
| `uwsp/qixiang/__init__.py` | package docstring, exports |
| `uwsp/qixiang/outputs.py` | `write_output` (`mesh.write_timestep` + model times in `<name>.qixiang.json`), `output_steps`, `output_fields`, `ModelOutput` (rebuild the mesh from `<name>.mesh.00000.h5`, `read` fields into MeshVariables, `load` a step as a `Quagmire`, `read_raw` with h5py) |
| `uwsp/qixiang/network.py` | `RiverNetwork`, `Channel`, `tree_integral`, `tree_root` |
| `uwsp/qixiang/basins.py` | `Basins`, `hypsometric_curve` |
| `uwsp/qixiang/sediment.py` | `SedimentBudget` |
| `uwsp/qixiang/plotting.py` | `plot_map`, `plot_channels`, `plot_chi_map`, `plot_ksn_map`, `plot_profiles`, `plot_chi_profiles`, `plot_slope_area`, `plot_theta_sensitivity`, `plot_basins`, `plot_hypsometry`, `plot_sediment_budget` |
| `tests/test_qixiang.py` | 8 tests (1 and 2 ranks) |
| `examples/Tutorial_analysis/README.md` | overview, API, checks |
| `examples/Tutorial_analysis/A0-Model-Outputs.{py,ipynb}` | models `range` (uplift doubles at 3 Myr) and `foreland` (range + basin, G = 1), written with `qx.write_output` to `output_A0/` (~3 min) |
| `examples/Tutorial_analysis/A1-Read-Outputs.{py,ipynb}` | reading output |
| `examples/Tutorial_analysis/A2-River-Profiles-Chi-ksn.{py,ipynb}` | χ, ksn, profiles, slope–area, θ sensitivity, knickpoint |
| `examples/Tutorial_analysis/A3-Basin-Analysis.{py,ipynb}` | basin metrics, hypsometry, basins through time |
| `examples/Tutorial_analysis/A4-Sedimentation.{py,ipynb}` | sediment budget, mass balance, river mouths, deposits |
| `examples/Tutorial_analysis/figures_analysis/*.png` | 16 figures |

The notebooks are executed (outputs included). `output_A0/` is not included: A0 writes it.

## Changed files

- `uwsp/__init__.py`: docstring lists `uwsp.qixiang`; the note on the old module names now says they were
  renamed (the alias files were deleted).
- `README.md`: `qixiang/`, `Tutorial_analysis/` and `test_qixiang.py` in the tree; a new section
  "Geomorphic analysis"; the line listing the deleted alias modules removed.

No other uwsp module was changed. `uwsp` does not import `qixiang` itself: `from uwsp import qixiang`.

## Design

- **UW3 style.**
  - Results are P1 MeshVariables: `chi`, `ksn`, `ksn_local`, `flow_distance`, `strahler`, `channel_mask`,
    `basin`, `S_ch`, and `Qs_budget`.
  - Definitions are sympy expressions of them: `ksn_local_fn = S * A**theta_ref`,
    `dchi_dx_fn = (A_0/A)**theta_ref`, and $Q_s$ = `upstream_integral(E.sym[0] - D.sym[0])`.
  - $\theta_{\mathrm{ref}}$ and $A_0$ are `uw.expression`: set `.sym`, then `update()`.
- **The tree.**
  - Each node drains to its steepest receiver, `sp.down_neighbour[1]`, as in TopoToolbox and landspy.
  - Outflow nodes are made sinks: on a flat boundary Quagmire's steepest neighbour of an outflow node can
    be the next boundary node.
  - The area is `sp.upstream_area`, the MFD area if `downhill_neighbours > 1`.
- **Sums up the tree.** $L$ and $\chi$ are done by pointer jumping ($\log_2$ of the longest path in
  vectorised passes). `tree_root` flags receiver cycles with −1.
- **Regression ksn and slope** (landspy `calculateGradients`): least squares over `2 npoints + 1` nodes,
  down the receivers and up the main-stem donors (the donor with the largest $A$).
- **Strahler order:** level by level from the heads.
- **Parallel.** The tree is gathered on every rank (allgather of owned nodes by global id); fields are
  written back on each rank's own nodes. The plots are serial.
- **Sediment export.** It is the flux the interior nodes hand to the outflow nodes, $\mathbf D(Q_s\mathcal M)$.
  Summing $Q_s$ over the outflow nodes counts sediment several times, because Quagmire's network passes
  flow along a flat outflow edge.

## Checks

| Check | Result |
|---|---|
| steady state ($k_s = U/K = 100$ m): median local / regression ksn | 100.00 / 100.00 m |
| trunk $z(\chi)$ fit; slope–area fit | 99.5 m ($R^2$ 0.99998); $k_s$ 100.2 m, $\theta$ 0.500 |
| best $\theta_{\mathrm{ref}}$ ($\chi$ collinearity) | 0.50 (= m/n) |
| knickpoint $\chi$ vs $K A_0^m (t - t_0)$ at 50–300 kyr | 0.51 / 1.02 / 1.49 / 1.97 / 3.00 m vs 0.5 / 1 / 1.5 / 2 / 3 m |
| sediment mass balance (export vs production − deposition) | 6e-16 |
| exported volume after 3 Myr: topography vs integrated rates | 899.1 vs 898.6 km³ |
| tests | all 91 pass (serial); `test_qixiang.py` 8/8 on 2 ranks |

## Notes

- The device has an empty folder `examples/Tutorial_analysis ` (with a trailing space); the tutorials went
  into `examples/Tutorial_analysis` (no space).
- `ModelOutput` reads any `mesh.write_timestep` output, e.g. `examples/Tutorial` Ex9's `output_ex9`. A mesh
  whose outflow boundary is not `Outflow` / `All_Boundaries` needs `outflow_boundaries=[...]`. Without the
  `.qixiang.json` file the step times are `nan`.
- `SedimentBudget` assumes an uplift rate constant in time, and volumes of rock (no porosity).
