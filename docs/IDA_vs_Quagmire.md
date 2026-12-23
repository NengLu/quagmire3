# IDA and Quagmire: two ways to accumulate flow

*CouplingQuagmire / quagmire3, 2026-11-16.*

**Papers.**

- **IDA:** Richardson, Hill & Perron (2014), *IDA: An implicit, parallelizable method for calculating drainage area*, Water Resour. Res. 50, 4110–4130.
- **Quagmire:** Moresi, Mather & Beucher (2018), *Localising feedback mechanisms in eroding landscapes*. Quagmire, and so quagmire3, implements this method.

**Measurements** are from quagmire3 on underworld3 / PETSc 3.25. The test surface is the dome of benchmark B1.2: 126,294 nodes, nodes 0.5 km apart, steepest-neighbour routing.

## 1. The common ground: one linear system

Both methods start from the same statement. The drainage area of a node is its own area plus the shares of its upstream neighbours:

$$a_i = b_i + \sum_j w_{ji}\, a_j \qquad\Longleftrightarrow\qquad (\mathbf I - \mathbf D)\,\mathbf a = \mathbf b .$$

Here $b_i$ is the node area (or rainfall × area), $w_{ji}$ is the fraction of node $j$'s flow sent to $i$, and $\mathbf D$ is the downhill matrix: the IDA paper's $\mathbf W^T$, Quagmire's `downhillMat`.

- Both build $\mathbf D$ as a sparse, distributed PETSc matrix.
- Both accept single-direction (D8-like) or multiple-direction weights.
- Both give the same answer. In our test the two agree to $10^{-15}$.

The flow graph has no cycles, so $\mathbf D$ is **nilpotent**: $\mathbf D^L = 0$, where $L$ is the number of hops on the longest flow path. Hence

$$\mathbf a = (\mathbf I - \mathbf D)^{-1}\mathbf b = \sum_{k=0}^{L-1}\mathbf D^k\,\mathbf b \quad\text{(a finite sum).}$$

The two papers differ in how they evaluate this.

## 2. How they solve it

| | Quagmire / quagmire3 (`cumulative_flow`) | IDA |
|---|---|---|
| Formulation | Explicit series $\sum_k \mathbf D^k \mathbf b$: "move everything one step downhill, add, repeat" (Moresi et al., Eq. 7–8) | Implicit: solve $(\mathbf I - \mathbf D)\mathbf a = \mathbf b$ with a preconditioned iterative solver (Eq. 4) |
| Algorithm, in solver terms | **Richardson iteration with no preconditioner**, from $\mathbf a_0 = \mathbf b$ | Any PETSc KSP + PC. Best found: Richardson with an ILU-type preconditioner (Euclid) |
| Iterations | Exactly $L$, the longest flow path in hops | Set by the preconditioner. In serial an exact (LU / topologically ordered) factor needs 1. In parallel, about the number of partition crossings along the longest river |
| Cost | $L$ sparse mat-vecs, each with neighbour communication, plus a global reduction per iteration | PC setup + a few preconditioned iterations |
| How the cost grows | $L \propto$ river length / $\Delta x$, so iterations grow with resolution | Iterations nearly independent of resolution (local part solved exactly) |
| Initial guess | Not used (always starts from $\mathbf b$) | The previous time step's $\mathbf a$ (a warm start for landscape evolution models) |
| Extra tricks | Powers of $\mathbf D$: $\mathbf q_{i+s} = (\sum_{j\le s}\mathbf D^j)\,\mathbf q_i$, fewer but denser mat-vecs (Eq. 9–10; Tutorial Ex4) | **Hybrid IDA:** serial recursion in each subdomain, then a solve only for the nodes fed across partition boundaries. More than 100× faster than plain IDA |
| Flow directions | Built on unstructured triangulations (sphere included). $N$ lowest (or steepest) neighbours, weights $\propto S^{1/2}$ | Input from a DEM preprocessing step (D8, D∞; HydroSHEDS rasters) |
| Basin delineation | Labels propagated **uphill** along the steepest tree, taking the max of the labels (iterative sweeps, $O(L)$) | The same linear system with outlet labels in $\mathbf b$. With MFD the labels add up and become ambiguous |
| Scope | Part of a full landscape-evolution code: pit filling, smoothing, erosion, coupling | Only the drainage-area kernel, plus basin delineation |

**The key observation.** Quagmire's cascade *is* the IDA linear system solved with the simplest possible solver: unpreconditioned Richardson. In quagmire3 the cascade and `KSPRICHARDSON` with `PCNONE` take the same number of iterations (221 vs 220) and give the same result to $10^{-16}$. IDA's contribution is to treat this as a linear-algebra problem, where a good preconditioner and a warm start can remove most of the iterations.

## 3. Measured in quagmire3

Same $\mathbf D$ (`sp.downhillMat`) and same right-hand side. Times include the KSP and PC setup. Relative tolerance is $10^{-10}$, and every solution matches the cascade to $10^{-15}$–$10^{-11}$.

| Method | Iterations, 1 rank | Time, 1 rank | Iterations, 4 ranks* | Time, 4 ranks* |
|---|---|---|---|---|
| Quagmire cascade (`cumulative_flow`) | 221 | 245–319 ms | 223 | 3.9 s |
| Richardson, no PC (= the cascade as a KSP) | 220 | 159 ms | 222 | 2.05 s |
| Richardson, Jacobi | 220 | 178 ms | 222 | 2.16 s |
| **Richardson, block-Jacobi + ILU(0)** | **14** | **25 ms** | **17** | **0.18 s** |
| GMRES, block-Jacobi + ILU(0) | 14 | 40 ms | 17 | 0.33 s |
| BiCGStab, block-Jacobi + ILU(0) | 14 | 52 ms | 15 | 0.52 s |
| Richardson, ASM + ILU(0) | 14 | 46 ms | 14 | 0.22 s |
| Richardson, block-Jacobi + LU | 1 | 39 ms | 11 | 0.13 s |
| GMRES, no PC | did not converge in 100,000 iterations | — | — | — |

\* The test machine has 2 cores, so the 4-rank runs are oversubscribed. Absolute 4-rank times are inflated. The iteration counts and ratios are the meaningful part.

**With three receivers (N = 3, 1 rank).**

- Cascade: 293 iterations, 0.40 s.
- Richardson + block-Jacobi ILU(0): 36 iterations, 0.08 s.
- BiCGStab + block-Jacobi ILU(0): 18 iterations, 0.09 s.

**Warm start after one erosion step** (IDA §6.3):

| Method | 1 rank: cold → warm | 4 ranks: cold → warm |
|---|---|---|
| Unpreconditioned | 219 → 194 iterations | 220 → 204 iterations |
| Richardson + block-Jacobi ILU(0) | 15 → 14 iterations | 17 → 12 iterations (168 → 124 ms) |

This is modest, as IDA found during the early, fast-changing stage of a run. They report about a 2× saving near steady state.

**Reading the results.**

- **Preconditioning wins.** It cuts the iterations by 13–16× in serial and in parallel, and the time by 6–12× in serial and 11–22× on 4 ranks. The cascade's cost is the longest river in hops, and every hop is a communication round.
- **Why ILU(0) does not finish in one iteration.** quagmire3 numbers the nodes in mesh order, not in flow order. If the nodes were ordered topologically (the "stack" of Braun & Willett 2013), $\mathbf I - \mathbf D$ would be triangular and its ILU(0) exact. That is the serial-recursion half of hybrid IDA. Block-Jacobi + LU shows the limit: 1 iteration in serial, 11 on 4 ranks, set by how often rivers cross partition boundaries.
- **Restarted Krylov methods without a preconditioner fail.** A nilpotent operator with long chains needs a Krylov space as large as $L$, and GMRES(30) never builds it. Quagmire's plain cascade is robust where unpreconditioned GMRES is not.

## 4. Which is better?

**For computing drainage area, IDA's approach is better**, and it is not a different model. It solves exactly the same equations as Quagmire, and gives the same answer, with fewer, cheaper, communication-light iterations:

- Quagmire's cascade costs $O(L)$ mat-vecs, with a communication round each. $L$ grows with resolution and with river length. Continental rivers at fine resolution reach thousands of hops.
- A preconditioned solve is close to $O(1)$ iterations per partition crossing. It also scales to many cores and GPUs (IDA §5).
- In a landscape-evolution loop the previous step's area is a free initial guess.

**What Quagmire's formulation still offers.**

- **Simplicity and robustness.** No solver choices, no setup, no failure modes. Every iteration is a physically meaningful "one step downhill" partial sum, and it can stop early for a truncated integral.
- **Integration.** The same $\mathbf D$ is reused for every upstream integral: discharge, sediment flux (the Yuan et al. deposition sweep), uphill propagation and catchments. All of these could switch to a KSP solve in the same way.
- **The surrounding model.** Unstructured and spherical meshes, multiple-receiver weights, pit filling and the coupling to underworld3. IDA does not address any of these.

**Recommendation for quagmire3.**

- **Change.** Keep the matrix formulation, but replace the cascade's fixed-point loop in `cumulative_flow` with a PETSc KSP solve: Richardson + block-Jacobi ILU(0), warm-started from the previous result. Keep the cascade as a fallback option.
- **Gain.** On this mesh: 220 → 14–17 iterations and about 10× less time, with no change in the result.
- **Next step: hybrid IDA.** Order each partition's nodes by flow (a topological sort) so the local factor is exact. Only rivers that cross partition boundaries then need iterations. *Done on one rank (2026-11-29), see below.*

**Implemented (2026-11-18), benchmark P1.** `Quagmire(..., flow_solver="ksp")` is now the default; `"cascade"` keeps Quagmire's loop.

- **The solver.** `cumulative_flow` solves $(\mathbf I - \mathbf D)\mathbf a = \mathbf v$ with Richardson + block-Jacobi ILU(0). PETSc options under the prefix `quagmire3_flow_` override it.
- **Warm starts.** Each quantity is warm-started under its own key: drainage area, each upstream integral, and the discharge and sediment flux of each erosion model. `sp.flow_warm_start = False` turns this off.
- **Fallback.** If the solve does not converge, it falls back to the cascade; `sp.flow_stats` counts the fallbacks.

P1 results:

| | 1 rank | 2 ranks |
|---|---|---|
| Drainage area, 8k – 258k nodes, one receiver | 4–9× faster (22 iterations vs 319 at 258k nodes) | about 5–6× faster |
| Drainage area, three receivers | 3–5× faster | 2–3× faster |
| 100 kyr landscape run: time in `cumulative_flow` | 18.1 s → 2.8 s | 8.9 s → 1.8 s |
| Same run: total time | 45 s → 30 s | 23 s → 16 s |

The landscape is the same to $10^{-12}$ m.

Building $\mathbf I - \mathbf D$ with MatShift was the first version. It inserts a diagonal into a matrix without one, and was very slow in parallel; it was then built by MatAXPY onto a preallocated identity, and since 2026-11-29 $\mathbf I - \mathbf D^T$ is assembled directly from CSR with the network and transposed.

**Hybrid IDA, local half (2026-11-29), benchmarks P1 and P2.** `Quagmire(..., flow_pc=...)` chooses the block solve: `"topological"` sorts each rank's nodes into flow levels (Kahn's algorithm) and solves its block exactly by one sweep (`src/quagmire3/flow.py`, a PETSc Python preconditioner); `"ilu"` is ILU(0) as above; `"auto"` (default) uses the first on one rank and the second on several.

| P1 dome, drainage area, 1 rank | ILU(0) | topological |
|---|---|---|
| 126k nodes, one receiver | 15 iterations, 26 ms | 1 iteration, 15 ms |
| 258k nodes, one receiver | 22 iterations, 76 ms | 1 iteration, 32 ms |
| 126k nodes, three receivers | 39 iterations, 74 ms | 1 iteration, 17 ms |
| 258k nodes, three receivers | 51 iterations, 200 ms | 1 iteration, 35 ms |

On 2 ranks the iterations of both are set by the partition crossings (126k nodes: 20 and 18 with one receiver, 74 and 62 with three), because rivers that run along a partition cut cross it again and again. The numpy sweep then costs more per iteration than PETSc's compiled ILU(0), hence `"auto"`. IDA's other half, a reduced system over the boundary nodes solved before the final sweep, is not implemented.

## 5. Other differences in emphasis

- **Mesh sensitivity of the network.** The Quagmire paper stresses it. On a symmetric dome, single-receiver flow paths make "compelling but erroneous" dendritic networks from the triangulation alone (their Fig. 3). Second and third receivers reduce this. IDA does not discuss it, because it works on rasters with given directions.

  Our benchmarks B1, B1.2 and B3 quantify the effect, and show that choosing receivers by steepest slope rather than lowest height reduces it further. See `Slope_rules_analysis.md`.
- **Resolution matters for slope.** IDA argues that drainage area at high resolution matters mainly because it lets slope and area be computed together meaningfully. Its 3-arc-second North America run shows the gain for sediment-yield prediction. That echoes our finding in B5: the slope that enters stream power must be the bed slope along the flow, the downstream slope, not a smoothed nodal gradient.
