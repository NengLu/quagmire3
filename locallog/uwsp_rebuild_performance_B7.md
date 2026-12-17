# uwsp network rebuild: the changes of Flow_solver_KSP_vs_cascade.md §3.4 (2026-11-29)

Supersedes "Possible next steps: Hybrid IDA" in `uwsp_flow_solver_B6.md`. Committed to `~/env/Claude outputs/coupling/CouplingQuagmire/` on 2026-11-29 (51 files).

## What changed (uwsp/surfaceprocessing.py, new uwsp/_flowpc.py)

- **MeshVariable writes:** `_write_variable` writes straight into `var._base_var._lvec` (uw3 wraps variables in `EnhancedMeshVariable`), with a cached sub-DM for the ghost sync, then `_increment()`, `mesh._stale_lvec = True`. Falls back to `var.array[...]` if units or internals differ. The uw3 array path built a new sub-DM per write (~60 ms per field at 126k nodes).
- **Fields on access:** `upstream_area` and `slope` are properties backed by `_upstream_area_var` / `_slope_var`; the graph arrays stay in `_pending` and are written (slope computed) when read. `_graph_values` serves uwsp's own fields (mask, nodal area, drainage area, slope) from cached graph arrays keyed on the variable's `_state`; any expression branch calls `refresh_fields()` first. `mask` is written only when it changes. Users reading via `mesh.vars` should call `sp.refresh_fields()`.
- **Receivers:** neighbour distances and tie keys cached at init (`_nb_distance`, `_nb_tie`); N vectorised argmax passes replace `lexsort`; identical receivers incl. ties (tested against the full sort).
- **Matrices:** `_assemble_network` assembles D^T (`_U`) and I − D^T (`_IU`) from CSR with ADD_VALUES, `downhillMat = _U.transpose(PETSc.Mat())`; when receivers are unchanged, values are overwritten in place and `transpose(out=...)` reuses. **petsc4py gotcha:** `Mat.transpose()` with no argument is IN PLACE.
- **Hybrid IDA local half:** `FlowLevels` (Kahn's algorithm by levels, dense (N, n) layout, dedupe by last-write trick) and `TopologicalBlockPC` (petsc4py Python PC, `solve_down` / `solve_up` with one `np.add.at` per level). `flow_pc={"auto","topological","ilu"}`; auto = topological on 1 rank, ILU on several (in parallel both need crossings-many iterations — rivers zig-zag along partition cuts — and the numpy sweep costs more per iteration; Krylov acceleration did not help).

## Results (old and new code timed on the same machine)

**Speed.**

| | Before | After |
|---|---|---|
| One rebuild, 126k nodes, 1 receiver | 330 ms | 65–83 ms |
| One rebuild, 126k nodes, 3 receivers | 458 ms | 116–128 ms |
| One rebuild, 2 ranks, 32k nodes, 1 receiver | 43 ms | 10–17 ms |
| One rebuild, 2 ranks, 32k nodes, 3 receivers | 63 ms | 23–37 ms |
| B6 100 kyr run | 22.8 s | 3.1 s |
| NM2 | 1300 s | 158 s |
| NM3 (FE-solve bound) | 160 s | 126 s |
| NM4 | 311 s | 35 s |
| NM5 | 180–470 s | 22–86 s |
| NM6 | 66 s | 15 s |
| NM7 | 229 s | 32 s |

Reading `upstream_area` and `slope` after a rebuild adds about 25 ms at 126k nodes. All science results are unchanged.

**Rebuild stages** (126k nodes, 1 rank, 1 receiver).

| Stage | Before | After |
|---|---|---|
| Write MeshVariables | 150 ms | 2 ms |
| Receivers | 69 ms | 22 ms |
| Matrices | 20 ms | 15 ms |
| Drainage area | 23 ms | 23 ms |
| Other | 26 ms | 2 ms |

**KSP for the drainage area** (B6 dome, 1 rank).

| | ILU(0) (before) | Topological block solve (after) |
|---|---|---|
| Iterations, 1 receiver | 15–22 | 1 |
| Iterations, 3 receivers | 25–51 | 1 |
| Time, 258k nodes, 3 receivers | 200 ms | 35 ms |

**Against fastscapelib** (126k nodes, same machine).

| | fastscapelib | uwsp before | uwsp after |
|---|---|---|---|
| Single flow | 17 ms | 330 ms (19×) | 65–83 ms (4–5×) |
| Multiple flow | 47 ms | 458 ms (10×) | 116–128 ms (2.5–3×) |

## Tests and docs

- `tests/test_uwsp_rebuild.py` (22 tests): receivers = lexsort reference, D = former assembly (also after in-place update), topological = ILU = cascade, fields never stale, direct write = array write. Suite: 79 pass serial; 75 pass + 4 skipped on 2 ranks.
- New benchmark `examples/Benchmarks/B7-RebuildCost.py`; B6 has ILU vs topological columns and a 4-run 6c.
- Docs updated: Flow_solver_KSP_vs_cascade.md (+ _cn) §2.2/2.4/2.5/2.6/2.7/3.x, new §3.5; IDA_vs_Quagmire.md; uwsp_summary.md; READMEs; LEM_comparison.md; NM1–NM7 rerun with new timings; notebooks regenerated without outputs.

## Environment note

The cloud workspace was reset before this work; underworld3 was rebuilt from `underworldcode/underworld3` development (2026-11-25) with conda-forge PETSc 3.25, so timings are from that build.
