# 6. Performance: timing and scaling

These examples measure cost, not correctness. Times depend on the machine; compare runs on the same one.

```bash
cd examples/6_Performance
python P1-FlowSolver.py                   # ~20 min serial (cascade vs KSP flow solver)
mpiexec -n 2 python P1-FlowSolver.py      # the same on 2 ranks (largest mesh left out)
python P2-RebuildCost.py                  # ~5 min (network rebuild, stage by stage)
mpiexec -n 2 python P2-RebuildCost.py     # the same on 2 ranks (126k mesh left out)
bash P3-run_scaling.sh                    # strong / weak scaling runs (cluster; edit the rank counts)
python P3-plot_scaling.py                 # figure from the timings
```

P1 and P2 use the helpers of `../2_Benchmarks_Analytic/benchmark_utils.py` (they add that folder to
`sys.path`). P1 and P2 were B6 and B7; P3 was `Scaling/quagmire-scaling.py`.

## Gallery

| Example | Typical figures |
|---|---|
| **[P1](P1-FlowSolver.py)**<br>KSP vs cascade: agreement, iterations and cost against mesh size; 1 and 2 ranks | <img src="figures/P1_flow_solver_np1.png" width="420"> <img src="figures/P1_flow_solver_np2.png" width="420"> |
| **[P2](P2-RebuildCost.py)**<br>the network rebuild after a height change, stage by stage, before and after the B7 changes | <img src="figures/P2_rebuild_cost_np1.png" width="420"> <img src="figures/P2_rebuild_cost_np2.png" width="420"> |
| **[P3](P3-Scaling.py)**<br>strong scaling of the T1.4 planet on a spherical manifold and a shell surface | <img src="figures/P3_scaling_strong.png" width="420"> |

## P1 — flow solver: IDA-style KSP vs Quagmire's cascade

`P1-FlowSolver.py` compares two ways to solve $(\mathbf I - \mathbf D)\,\mathbf a = \mathbf v$ in `cumulative_flow`:

- `flow_solver="ksp"` (default): PETSc Richardson + block Jacobi, warm-started (IDA, Richardson et al. 2014). The block solve is `flow_pc`: `"topological"` (exact, a sweep in flow order: hybrid IDA), `"ilu"` (ILU(0) in mesh order, the former default), or `"auto"` (default: topological on one rank, ILU(0) on several);
- `"cascade"`: Quagmire's $\sum_n \mathbf D^n\mathbf v$.

The test surface is the B1.2 dome. Figures: `P1_flow_solver_np1.png`, `P1_flow_solver_np2.png`. Rerun 2026-11-29.

- **Agreement.** The solvers agree to 1e-16 – 1e-11, downhill and uphill, for 1–3 receivers.
- **Iterations.** The cascade needs one mat-vec per hop of the longest river. ILU(0) needs 5–51; the exact block solve one, on one rank.

**Drainage area (1 rank).**

| receivers | nodes | cascade mat-vecs | KSP its, ILU(0) | KSP its, topological | cascade (ms) | ILU(0) (ms) | topological (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 8,012 | 72 | 5 | 1 | 3.0 | 0.7 | 1.0 |
| 1 | 31,731 | 124 | 8 | 1 | 23 | 3.6 | 3.7 |
| 1 | 126,294 | 218 | 15 | 1 | 229 | 26 | 15 |
| 1 | 257,612 | 319 | 22 | 1 | 740 | 76 | 32 |
| 3 | 31,731 | 164 | 25 | 1 | 43 | 12 | 4.2 |
| 3 | 126,294 | 293 | 39 | 1 | 328 | 74 | 17 |
| 3 | 257,612 | 410 | 51 | 1 | 1055 | 200 | 35 |

**On 2 ranks** (126k nodes) the partition crossings set the iterations of both block solves (ILU(0) 20, topological 18 with one receiver; 74 and 62 with three), and ILU(0)'s compiled iterations are cheaper (26 vs 93 ms; 107 vs 509 ms). Hence `flow_pc="auto"`.

**100 kyr landscape run** (31,731 nodes, 55 steps, 440 calls):

| | cascade | KSP ILU(0), warm | KSP topological, cold | KSP topological, warm |
|---|---|---|---|---|
| mean iterations per call, 1 / 2 ranks | 124 / 124 | 5.0 / 6.3 | 1.0 / 9.1 | 0.8 / 4.2 |
| time in `cumulative_flow`, 1 rank | 14.9 s (90 %) | 1.9 s | 1.9 s | 1.8 s |
| whole run, 1 rank | 16.5 s | 3.3 s | 3.4 s | 3.4 s |
| whole run, 2 ranks | 10.5 s | 4.4 s | 9.8 s | 5.6 s |
| max \|h − h_cascade\| | — | 4.5e-13 m | 4.5e-13 m | 3.4e-13 m |

- **Where the time went.** Until the rebuild changes of P2 the KSP run took 22.8 s on this machine (29 s on the machine of 2026-11-24), 90 % of it in rebuilding the flow network. Now it takes 3.1–3.4 s and the flow solves are about half of it.
- **Parallel mesh building.** Building the 258k-node surface is slow on 2 ranks (`mesh_from_points` and the node graph, not the flow solver), so that size is left out in parallel.

## P2 — the cost of a network rebuild

`P2-RebuildCost.py` measures the rebuild after a height change, before and after the changes of `docs/Flow_solver_KSP_vs_cascade.md` §3.4 (figure `P2_rebuild_cost_np1.png`, `_np2.png`):

| Stage | Before | Now |
|---|---|---|
| write MeshVariables | `var.array[...] = ...` (a new sub-DM per write), every field after every change | direct writes into the PETSc vector, cached sub-DM; `upstream_area` and `slope` written when read |
| receivers | distances recomputed; `lexsort` of every row | distances cached; N vectorised `argmax` passes |
| downhill matrix | per receiver: assemble, copy, transpose, scale, MatAXPY | one CSR assembly of $\mathbf D^T$ and $\mathbf I-\mathbf D^T$, one transpose; in place when the receivers are unchanged |
| drainage area | block-Jacobi ILU(0) | exact flow-order block solve on one rank |
| nodal slope | every rebuild | when read |

- **7a. Same network.** Receivers equal a full sort (both rules, 1–4 receivers, flats) and the downhill matrix equals the former per-receiver assembly exactly, on 1 and 2 ranks.
- **7b. Cost** (former code measured on the same machine; times vary by ±15 % between runs):

| | former rebuild | now | + reading `upstream_area`, `slope` |
|---|---|---|---|
| 1 rank, 32k nodes, 1 / 3 receivers | 82 / 107 ms | 15–20 / 29–30 ms | 21–26 / 34–36 ms |
| 1 rank, 126k nodes, 1 / 3 receivers | 330 / 458 ms | 70–83 / 119–123 ms | 96–109 / 143–148 ms |
| 2 ranks, 32k nodes, 1 / 3 receivers | 43 / 63 ms | 10–17 / 23–32 ms | 15–25 / 29–38 ms |

- **7c. KSP iterations.** One rank: ILU(0) 1 / 26–40 (1 / 3 receivers), the exact block solve 1 / 1. Two ranks: both ~8 / ~40, set by the partition crossings.

