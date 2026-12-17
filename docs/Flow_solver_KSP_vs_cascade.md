# Flow accumulation in quagmire3: the KSP solver against Quagmire's cascade, and why the network rebuild was slow

*CouplingQuagmire / quagmire3, 2026-11-24; calculation sections expanded 2026-11-25; rebuild changes of §3.4 implemented and measured 2026-11-29 (§3.5).*

**Sources.**

- `src/quagmire3/flow.py`, formerly `surfaceprocessing.py` (`cumulative_flow`, `_cumulative_flow_ksp`, `_cumulative_flow_verbose`, `_rebuild_flow_routing`).
- Benchmarks B6 (`examples/Benchmarks/B6-FlowSolver.py`), B7 (`B7-RebuildCost.py`) and NM1 (`examples/Benchmarks_NM/`).
- `src/quagmire3/flow.py`: the exact block solve in flow order (hybrid IDA, §2.2).
- `docs/figures/make_flow_solver_figures.py`, which makes every figure and timing in this note (serial, 2-core machine).
- Background: `docs/IDA_vs_Quagmire.md`.

---

## 1. The problem: adding up everything upstream

### 1.1 In words

Every landscape model needs, at every node, the total of some quantity collected from all the nodes upstream of it:

| Quantity | Source per node $v_i$ | Result $a_i$ |
|---|---|---|
| drainage area (`sp.upstream_area`) | node area $A_i$ | upstream area (m²) |
| water discharge | rainfall $P_i A_i$ | discharge $Q_i$ (m³/yr) |
| sediment flux | eroded volume $E_i A_i$ | sediment flux $Q_{s,i}$ (m³/yr) |

The rule is the same for all of them: **what a node passes on = what it receives from upstream + what it makes itself.** quagmire3 does this at least once after every height change (the drainage area), and the erosion models do it more often: one `ErosionDepositionPrecipitation` step makes 8 such calls (B6). So the speed of this one operation matters.

### 1.2 Who sends water where: receivers and weights

Each node $i$ sends its water to up to $N$ downhill neighbours, its **receivers** $r_1(i),\dots,r_N(i)$ (`downhill_neighbours = N`):

- the $N$ steepest neighbours by default (`neighbour_rule="slope"`);
- the $N$ lowest neighbours with `neighbour_rule="height"`.

With $N = 1$ all the water goes to one receiver (single flow direction, like D8). With $N > 1$ the water is split, in proportion to the square root of the slope:

$$
w_{ik} = \frac{s_{ik}^{\,1/2}}{\sum_{l=1}^{N} s_{il}^{\,1/2}},\qquad
s_{ik} = \frac{h_i - h_{r_k(i)}}{\lVert\mathbf x_i - \mathbf x_{r_k(i)}\rVert},\qquad \sum_k w_{ik} = 1 .
$$

*Example.* A node with three receivers at slopes 0.09, 0.04 and 0.01 has $\sqrt{s}$ = 0.3, 0.2 and 0.1, which sum to 0.6. It sends $0.3/0.6 = 50\,\%$, $33\,\%$ and $17\,\%$ of its water to them. The weights always add to 1, so no water is lost or created.

A node with no lower neighbour (an outlet on the boundary, or a pit) is a **sink**: its water leaves the system there.

### 1.3 A worked example: six nodes

We use this small river tree throughout. Every node has area 1, so $v = (1,1,1,1,1,1)$, and every node has one receiver ($N = 1$):

```
   1     2
    \   /
      3     4
       \   /
         5
         |
         6   → outlet (sink)
```

Node 1 sends to 3, node 2 to 3, node 3 to 5, node 4 to 5, node 5 to 6. Node 6 is the outlet. The answer is easy to count by hand: nodes 1, 2 and 4 drain only themselves (1); node 3 drains 1 + 2 + 3 (3); node 5 drains 3's area + 4 + itself (5); node 6 drains everything (6):

$$\mathbf a = (1,\,1,\,3,\,1,\,5,\,6).$$

### 1.4 The same rule as a matrix

Collect the weights in the **downhill matrix** $\mathbf D$ (`sp.downhillMat`). Column $i$ holds where node $i$ sends its water; row $j$ holds what node $j$ receives:

$$
D_{ji} = \text{fraction of node } i\text{'s water that goes to node } j .
$$

For the example (rows = receiver, columns = donor; blank = 0):

$$
\mathbf D =
\begin{pmatrix}
\cdot&\cdot&\cdot&\cdot&\cdot&\cdot\\
\cdot&\cdot&\cdot&\cdot&\cdot&\cdot\\
1&1&\cdot&\cdot&\cdot&\cdot\\
\cdot&\cdot&\cdot&\cdot&\cdot&\cdot\\
\cdot&\cdot&1&1&\cdot&\cdot\\
\cdot&\cdot&\cdot&\cdot&1&\cdot
\end{pmatrix}
\qquad
\begin{array}{l}
\text{row 3: node 3 receives from 1 and 2}\\
\text{row 5: node 5 receives from 3 and 4}\\
\text{row 6: node 6 receives from 5}\\
\text{column 6 is empty: node 6 is a sink}
\end{array}
$$

Multiplying a vector by $\mathbf D$ moves every node's content **one hop downhill**: $(\mathbf D\mathbf q)_j$ is what node $j$ receives in one hop from its donors. With MFD a column has up to $N$ entries (the weights), which add to 1.

"What a node passes on = what it receives + what it makes" is then, for every node $j$ at once:

$$
a_j = v_j + \sum_i D_{ji}\,a_i
\qquad\Longleftrightarrow\qquad
\mathbf a = \mathbf v + \mathbf D\,\mathbf a
\qquad\Longleftrightarrow\qquad
\boxed{(\mathbf I - \mathbf D)\,\mathbf a = \mathbf v}
$$

Check on the example, row 5: $a_5 = v_5 + a_3 + a_4 = 1 + 3 + 1 = 5$. ✓

This is the equation of IDA (Richardson et al. 2014), who write it with $\mathbf W = \mathbf D^T$. **Everything below is two different ways of solving this one linear system.**

### 1.5 Two useful properties of $\mathbf D$

**It has a finite power series.** Water only flows downhill (ties are broken by a fixed key), so the flow graph has no loops. After $L$ hops, where $L$ is the number of hops on the longest flow path, every drop has left through a sink: $\mathbf D^L = 0$ (*nilpotent*). In the example $L = 3$ (1 → 3 → 5 → 6). So the inverse is a finite sum,

$$
\mathbf a = (\mathbf I - \mathbf D)^{-1}\mathbf v = \mathbf v + \mathbf D\mathbf v + \mathbf D^2\mathbf v + \dots + \mathbf D^{L-1}\mathbf v ,
$$

and each term has a direct meaning: $\mathbf D^n\mathbf v$ is the water that arrives at each node from exactly $n$ hops upstream.

**It is triangular in the right order.** If the nodes are numbered so that every donor comes before its receiver (a *topological* or "stack" order, Braun & Willett 2013), every nonzero of $\mathbf D$ is below the diagonal and $\mathbf I - \mathbf D$ is lower triangular with 1 on the diagonal. The example is already numbered this way, which is why $\mathbf D$ above is strictly lower triangular. Then one forward substitution, top row to bottom row, solves the system exactly:

| step | equation | value |
|---|---|---|
| row 1 | $a_1 = v_1$ | 1 |
| row 2 | $a_2 = v_2$ | 1 |
| row 3 | $a_3 = v_3 + a_1 + a_2$ | 3 |
| row 4 | $a_4 = v_4$ | 1 |
| row 5 | $a_5 = v_5 + a_3 + a_4$ | 5 |
| row 6 | $a_6 = v_6 + a_5$ | 6 |

That is FastScape's O(n) algorithm: one sweep from the top of the stack to the bottom. A mesh's own numbering is not a flow order, so in quagmire3 $\mathbf I - \mathbf D$ has entries on both sides of the diagonal (Fig. 2, left). quagmire3 does not sort the nodes; it hands the matrix to an iterative solver instead.

---

## 2. Two solvers for the same equation

### 2.1 Quagmire's cascade (`flow_solver="cascade"`)

**Idea.** Evaluate the power series term by term: move the water one hop downhill, add it to the total, repeat until nothing is moving. Moresi, Mather & Beucher (2018), Eq. 7–8:

$$
\mathbf q^{(0)} = \mathbf v,\qquad \boldsymbol\delta^{(0)} = \mathbf v,\qquad
\boldsymbol\delta^{(k+1)} = \mathbf D\,\boldsymbol\delta^{(k)},\qquad
\mathbf q^{(k+1)} = \mathbf q^{(k)} + \boldsymbol\delta^{(k+1)} ,
$$

stopping when $\max_i|\delta^{(k)}_i - \delta^{(k+1)}_i| \le 10^{-8}\max_i\delta^{(0)}_i$. Here $\boldsymbol\delta$ is the water still in transit and $\mathbf q$ the running total.

```
DX0 = v ; DX1 = v
repeat
    DX1 = D · DX1            # move the water still in transit one hop downhill
    DX0 = DX0 + DX1          # add it to the total
until  max|ΔDX1| ≤ 1e-8 · max(v)   # one global reduction per iteration
```

**By hand on the example** (nodes 1–6):

| hop $k$ | in transit $\boldsymbol\delta^{(k)} = \mathbf D\boldsymbol\delta^{(k-1)}$ | total $\mathbf q^{(k)}$ | what happened |
|---|---|---|---|
| 0 | (1, 1, 1, 1, 1, 1) | (1, 1, 1, 1, 1, 1) | each node's own water |
| 1 | (0, 0, **2**, 0, **2**, **1**) | (1, 1, 3, 1, 3, 2) | 1, 2 → 3; 3, 4 → 5; 5 → 6 |
| 2 | (0, 0, 0, 0, **2**, **2**) | (1, 1, 3, 1, **5**, 4) | water from 1, 2 reaches 5; from 3, 4 reaches 6 |
| 3 | (0, 0, 0, 0, 0, **2**) | (1, 1, 3, 1, 5, **6**) | water from 1, 2 reaches 6 — done |
| 4 | (0, 0, 0, 0, 0, 0) | unchanged | nothing moves: stop |

Node 3 is final after 1 hop, node 5 after 2, the outlet after 3 = $L$. **The outlet is only correct once the water from the farthest node has walked the whole river, one hop per iteration.**

- **Iterations:** $L$ (+1 to detect that nothing moves). On a mesh, $L$ grows like the number of nodes along a river, i.e. like $1/\Delta x$: refining the mesh 2× doubles the iterations.
- **Cost per iteration:** one sparse mat-vec, $O(\mathrm{nnz}(\mathbf D))$, plus one halo exchange and one global max-reduction in parallel. Total $O(L\cdot\mathrm{nnz})$.
- **No setup**: nothing to build beyond $\mathbf D$.

**The cascade is a standard iterative method in disguise.** Richardson's iteration for a system $\mathbf A\mathbf a = \mathbf v$, with a "preconditioner" $\mathbf M$ (an easy-to-invert approximation of $\mathbf A$), is

$$
\mathbf a^{(k+1)} = \mathbf a^{(k)} + \mathbf M^{-1}\underbrace{\left(\mathbf v - \mathbf A\,\mathbf a^{(k)}\right)}_{\text{residual } \mathbf r^{(k)}} .
$$

In words: measure how far the current guess is from satisfying the equation (the residual), solve the easy system $\mathbf M\mathbf c = \mathbf r$ for a correction, add it. Put in $\mathbf A = \mathbf I - \mathbf D$, the trivial choice $\mathbf M = \mathbf I$, and $\mathbf a^{(0)} = 0$:

$$
\mathbf a^{(k+1)} = \mathbf a^{(k)} + \mathbf v - (\mathbf I - \mathbf D)\,\mathbf a^{(k)} = \mathbf v + \mathbf D\,\mathbf a^{(k)}
\quad\Longrightarrow\quad
\mathbf a^{(k)} = \sum_{n=0}^{k-1}\mathbf D^n\mathbf v ,
$$

which is exactly the cascade's running total. **The cascade is unpreconditioned Richardson iteration.** In quagmire3 the two take 221 and 220 iterations and agree to $10^{-16}$ (B6).

This also says how to make it faster: use a better $\mathbf M$. The next simplest, Jacobi ($\mathbf M = \mathrm{diag}(\mathbf A)$), changes nothing here, because the diagonal of $\mathbf I - \mathbf D$ is all ones: $\mathbf M = \mathbf I$ again (Fig. 3).

### 2.2 The preconditioned KSP solve (`flow_solver="ksp"`, the quagmire3 default)

**Idea.** Keep Richardson, but choose $\mathbf M$ so that one correction moves the water **across a whole rank's part of the mesh at once**, instead of one hop:

$$
\mathbf a^{(k+1)} = \mathbf a^{(k)} + \mathbf M^{-1}\left(\mathbf v - (\mathbf I - \mathbf D)\,\mathbf a^{(k)}\right),
\qquad \mathbf M = \operatorname{blockdiag}_p\left[\mathrm{ILU}_0\!\left((\mathbf I - \mathbf D)_{pp}\right)\right]
$$

- **Block-Jacobi** (`PCBJACOBI`): $\mathbf M$ keeps only the couplings *inside* each MPI rank $p$, the diagonal block $(\mathbf I - \mathbf D)_{pp}$, and drops the edges that cross from one rank to another. Each rank can then apply $\mathbf M^{-1}$ alone, with no communication.
- **ILU(0)** (PETSc's default sub-preconditioner): each block is solved with an incomplete LU factorisation, $\mathbf L\mathbf U \approx (\mathbf I - \mathbf D)_{pp}$, that keeps the sparsity pattern of the matrix. Applying it is one forward and one backward substitution over the rank's nodes.
- The outer loop is PETSc `KSPRICHARDSON`; GMRES works as well (§2.4) but needs more memory and inner products.
- **Exact block solve** (`flow_pc="topological"`, since 2026-11-29 the default on one rank). Instead of ILU(0), each rank solves its block *exactly* by sweeping its nodes in flow order: the "stack" of §1.5, built per rank by Kahn's algorithm in *levels* (level 0: nodes with no donors on the rank; level $\ell$: nodes whose donors are all in earlier levels). One `numpy.add.at` per level adds each level's flux to its receivers. This is the local half of hybrid IDA (§2.7), in `src/quagmire3/flow.py`, plugged into PETSc as a Python preconditioner. In serial the KSP then converges in **one iteration** for any number of receivers.

#### Worked example: two ranks

Split the six nodes over two ranks: rank 0 owns {1, 2, 3}, rank 1 owns {4, 5, 6}. Only one river edge, 3 → 5, crosses the cut. Each block happens to be in flow order here, so ILU(0) is exact on each block (see the next subsection for when it is not).

| iteration | residual $\mathbf r = \mathbf v - (\mathbf I - \mathbf D)\mathbf a$ | correction (each rank solves its block alone) | new $\mathbf a$ |
|---|---|---|---|
| start | — | — | (0, 0, 0, 0, 0, 0) |
| 1 | (1, 1, 1, 1, 1, 1) | rank 0: (1, 1, 3); rank 1: (1, 2, 3), not yet knowing node 3 drains into 5 | (1, 1, 3, 1, 2, 3) |
| 2 | (0, 0, 0, 0, **3**, 0): node 5 is missing the 3 units from node 3 | rank 1 pushes the 3 units down its block: (0, 3, 3) | (1, 1, 3, 1, **5**, **6**) ✓ |
| 3 | (0, 0, 0, 0, 0, 0) | — | converged |

After iteration 1 each rank has the right answer **for its own piece of river**. The only error left is the water that should have crossed the cut; iteration 2 carries it across and down the next rank's piece in one go. So:

> with exact block solves, the number of iterations is (the number of rank boundaries the longest river crosses) + 1, **independent of the river length $L$**.

The cascade needed 4 iterations here; on a 126k-node mesh it needs ~270 while this needs 1 in serial (one block, no cuts). This "solve each rank's part exactly, iterate only across ranks" scheme is the hybrid IDA of Richardson et al. (2014) (Fig. 1, right).

#### Why ILU(0) is not always exact: fill-in

In flow order a block is lower triangular, and its LU factorisation is just the matrix itself: no new entries, ILU(0) = exact. In the mesh's own numbering it may not be. Take a three-node river 3 → 1 → 2, numbered "middle first":

$$
\mathbf I - \mathbf D =
\begin{pmatrix}
1 & 0 & -1\\
-1 & 1 & 0\\
0 & 0 & 1
\end{pmatrix}
\quad
\begin{array}{l}
\text{row 1: node 1 receives from 3}\\
\text{row 2: node 2 receives from 1}\\
\text{row 3: node 3 receives nothing}
\end{array}
$$

Gaussian elimination adds row 1 to row 2 to remove the $-1$ at (2, 1), and that creates a new entry $-1$ at (2, 3): "node 2 also depends on node 3", through node 1. This is **fill-in**. ILU(0) only keeps entries where the matrix already had them, so it drops it. The resulting $\mathbf M$ differs from $\mathbf A$ by exactly that dropped entry, and with $\mathbf v = (1,1,1)$:

| iteration | $\mathbf a$ | residual norm |
|---|---|---|
| 1 | (2, 2, 1) | 1 — node 2 has not yet received node 3's water |
| 2 | (2, 3, 1) ✓ | 0 |

Each dropped fill entry is a link "two hops away" that the preconditioner does not see; the outer Richardson iteration supplies it. So in practice:

- **one receiver** on quagmire3's meshes (numbered roughly in rings): little fill, **1 iteration** on the cone, 15 on the B6 dome;
- **three receivers:** water splits and rejoins, much more fill is dropped, **39–51 iterations**;
- in both cases far fewer than the cascade's $L$ = 200–400, and the count grows only slowly with resolution.

Numbering each rank's nodes in flow order would make ILU(0) exact again (§3.4).

#### The error, in one line

Subtract the exact solution from the Richardson update: the error $\mathbf e^{(k)} = \mathbf a^{(k)} - \mathbf a$ obeys

$$
\mathbf e^{(k+1)} = (\mathbf I - \mathbf M^{-1}\mathbf A)\,\mathbf e^{(k)} .
$$

- $\mathbf M = \mathbf I$ (cascade): $\mathbf I - \mathbf M^{-1}\mathbf A = \mathbf D$, so the error moves one hop per iteration and vanishes after $L$.
- $\mathbf M$ = exact block solves: $\mathbf I - \mathbf M^{-1}\mathbf A$ is non-zero only on edges cut by the partition, so the error vanishes after (cuts crossed) + 1.
- $\mathbf M$ = ILU(0) blocks: in between; the error also lives on the dropped fill entries.

#### How quagmire3 runs it

| Step | What quagmire3 does | Where |
|---|---|---|
| Build $\mathbf A = \mathbf I - \mathbf D$ | $\mathbf I - \mathbf D^T$ is assembled from CSR with the network (row $i$: 1 and $-w_{ik}$ at node $i$'s receivers); $\mathbf A$ is its transpose, made on first use. When the receivers have not changed, both are updated in place. | `_assemble_network`, `_flow_operator` |
| PC setup | block Jacobi. `flow_pc="auto"` (default): the exact block solve in flow order on one rank (its levels are rebuilt only when the receivers change); ILU(0) of each local block on several ranks (§2.5). `"topological"` / `"ilu"` force one. | `_flow_solver` (prefix `quagmire3_flow_`), `_flow_levels`, `src/quagmire3/flow.py` |
| Initial guess | **warm start**: the previous solution of the same quantity (`warm_start` key). After a small height change most receivers are unchanged, so the old answer is already nearly right and the first residual is small. All ranks must agree to use it, so the decision is allreduced. | `_cumulative_flow_ksp` |
| Stop | $\lVert\mathbf v - \mathbf A\mathbf a\rVert_2 \le 10^{-12}\lVert\mathbf v\rVert_2$ (unpreconditioned norm, so the test measures the real mass-balance error) | `setTolerances(rtol=1e-12)` |
| Safety | zero right-hand side → return 0; no convergence → fall back to the cascade (`flow_stats["fallbacks"]`) | `cumulative_flow` |

![Fig. 1](figures/flow_algorithms.png)

*Fig. 1. Left four panels: the cascade on a 10-node river tree (numbers are the accumulated area $a_i$). One hop per mat-vec; the root is complete only after the longest path has been walked. Right: the block-Jacobi view. Each rank's block is solved at once; information only waits at the red edges, which are cut by the partition.*

![Fig. 2](figures/flow_sparsity.png)

*Fig. 2. Sparsity of $\mathbf I - \mathbf D$ for a 347-node mesh. In mesh order (left), entries lie on both sides of the diagonal and ILU(0) is an approximation. In stack (upstream-first) order (right) the matrix is lower triangular, so a single forward substitution is the exact solution. That is FastScape's O(n) algorithm.*

### 2.3 Why not plain GMRES?

GMRES (and every Krylov method) builds its answer from $\mathbf v, \mathbf A\mathbf v, \mathbf A^2\mathbf v, \dots$, one mat-vec per iteration, just like the cascade. With $\mathbf A = \mathbf I - \mathbf D$ these vectors only reach $k$ hops upstream after $k$ iterations, so without a preconditioner GMRES also needs about $L$ iterations. Restarted GMRES(30) throws its basis away every 30 iterations, before the water has crossed the domain, and stalls (table below). The preconditioner, not the Krylov method, is what removes the dependence on $L$.

### 2.4 Convergence (126k-node rough cone, serial)

| Receivers | Solver | Iterations | Wall time |
|---|---|---|---|
| 1 | Richardson, no PC (= the cascade) | 267 | 174 ms |
| 1 | Richardson, Jacobi | 267 | 190 ms |
| 1 | Richardson, block-Jacobi ILU(0) (the former default) | 1 | 5.0 ms |
| 1 | **Richardson, topological block solve** (default on 1 rank) | **1** | **13 ms** |
| 1 | GMRES, block-Jacobi ILU(0) | 1 | 5.2 ms |
| 1 | GMRES(30), no PC | did not converge (600) | 1594 ms |
| 1 | preonly, LU | 1 | 32 ms (factorisation) |
| 3 | Richardson, no PC (= the cascade) | 360 | 323 ms |
| 3 | Richardson, block-Jacobi ILU(0) (the former default) | 40 | 87 ms |
| 3 | **Richardson, topological block solve** (default on 1 rank) | **1** | **12.5 ms** |
| 3 | GMRES, block-Jacobi ILU(0) | 30 | 128 ms |
| 3 | GMRES(30), no PC | did not converge | 1722 ms |
| 3 | preonly, LU | 1 | 336 ms |

How to read it:

- **Jacobi = no PC**, as predicted: the diagonal is all ones.
- **ILU(0) wins over exact LU.** LU is exact (1 iteration) but its factorisation creates all the fill-in, and costs 3–6× more than a few cheap ILU(0) iterations (32 vs 5 ms, 336 vs 87 ms).
- **The topological block solve is exact without fill-in**: one iteration, for any number of receivers. With one receiver on this ring-numbered cone ILU(0) is also exact in practice and its compiled solve is cheaper (5 vs 13 ms); with three receivers the topological solve is 7× faster (12.5 vs 87 ms), and on the B6 dome it wins with one receiver too (§2.5).
- **Three receivers** need more iterations for every other method: the paths are longer in hops (360 vs 267) and ILU(0) drops more fill (40 vs 1).

![Fig. 3](figures/flow_convergence.png)

*Fig. 3. Residual histories.*

- **Cascade.** Unpreconditioned Richardson's residual grows, then collapses in one step once the flux has reached the outlets. This is the finite power series of §1.5.
- **Restarted GMRES without a preconditioner.** It stalls (§2.3).
- **Preconditioned solves.** They converge in a handful of iterations.

### 2.5 Benchmark B6: cascade vs KSP in quagmire3

**Drainage area, cold start** (B1.2 dome; rerun 2026-11-29 with both block solves, 1 rank).

| Receivers | Nodes | Cascade mat-vecs | KSP its, ILU(0) | KSP its, topological | Cascade | KSP ILU(0) | KSP topological | Speed-up vs cascade |
|---|---|---|---|---|---|---|---|---|
| 1 | 8,012 | 72 | 5 | 1 | 3.0 ms | 0.7 ms | 1.0 ms | 3.1 |
| 1 | 31,731 | 124 | 8 | 1 | 23 ms | 3.6 ms | 3.7 ms | 6.4 |
| 1 | 126,294 | 218 | 15 | 1 | 229 ms | 26 ms | 15 ms | 16 |
| 1 | 257,612 | 319 | 22 | 1 | 740 ms | 76 ms | 32 ms | 23 |
| 3 | 8,012 | 99 | 17 | 1 | 5.9 ms | 1.9 ms | 1.2 ms | 4.7 |
| 3 | 31,731 | 164 | 25 | 1 | 43 ms | 12 ms | 4.2 ms | 10 |
| 3 | 126,294 | 293 | 39 | 1 | 328 ms | 74 ms | 17 ms | 20 |
| 3 | 257,612 | 410 | 51 | 1 | 1055 ms | 200 ms | 35 ms | 30 |

- **Cascade iterations grow like $\sqrt{\text{nodes}}$.** On a 2-D mesh, 4× the nodes halves $\Delta x$ and doubles the number of hops along a river: 8k → 32k → 126k nodes gives 72 → 124 → 218.
- **ILU(0) iterations grow slowly** (5 → 22). They come from its dropped fill, not from the length of the rivers.
- **The exact block solve takes one iteration** at every size and for any number of receivers; above ~30k nodes it is 2–6× faster than ILU(0).
- **On 2 ranks** (126k nodes) both need the same iterations, set by the partition crossings: 20 (ILU) and 18 (topological) with one receiver, 74 and 62 with three. ILU(0)'s compiled iterations are cheaper (26 vs 93 ms; 107 vs 509 ms), so `flow_pc="auto"` uses ILU(0) on several ranks.

**100 kyr landscape run** (31,731 nodes, 55 steps, 440 calls; 1 rank).

| Solver | Mean iterations / call | Time in `cumulative_flow` | Whole run | Max $\lvert h - h_\text{cascade}\rvert$ |
|---|---|---|---|---|
| cascade | 124.2 | 14.9 s (90 %) | 16.5 s | — |
| KSP ILU(0), warm (the former default) | 5.0 | 1.9 s (57 %) | 3.3 s | 4.5e-13 m |
| KSP topological, cold | 1.0 | 1.9 s (56 %) | 3.4 s | 4.5e-13 m |
| KSP topological, warm (default on 1 rank) | 0.8 | 1.8 s (54 %) | 3.4 s | 3.4e-13 m |

On 2 ranks: cascade 10.5 s, ILU(0) warm 4.4 s (the default there), topological warm 5.6 s.

The warm start saves iterations: between steps most receivers do not change, so the previous answer is often already converged.

![B6](../examples/Benchmarks/figures_benchmarks/B6_flow_solver_np1.png)

**Where the time went.** With the former rebuild, the KSP run took 29 s on the machine of 2026-11-24 (22.8 s on this one) and **90 % of it was outside the solver**, mostly in rebuilding the flow network after each height change. That is the subject of section 3; after its changes the same run takes 3.1–3.4 s, and the flow solves are about half of it.

### 2.6 Side-by-side summary

| | Cascade (Quagmire) | KSP (quagmire3 default) |
|---|---|---|
| Equation | $\sum_n\mathbf D^n\mathbf v$ | $(\mathbf I-\mathbf D)\mathbf a = \mathbf v$ |
| Algorithm | repeated mat-vec (unpreconditioned Richardson) | Richardson + block Jacobi (exact flow-order block solve on 1 rank, ILU(0) on several), warm start |
| One iteration moves water | one hop | across a whole rank's part of the mesh |
| Iterations | $L$ (longest path, grows as $1/\Delta x$) | 1 rank: 1; several ranks: cut crossings (+ ILU(0) defects) |
| Setup per network | none | $\mathbf I-\mathbf D^T$ from CSR + one transpose; flow levels (1 rank) or ILU(0) factorisation |
| Communication | halo exchange + global reduction every hop | per iteration, but far fewer iterations |
| Memory | $\mathbf D$ + 3 vectors | $\mathbf D$, $\mathbf A$, ILU factor + Richardson vectors |
| Robustness | always converges in $L$ steps | converges here; falls back to the cascade otherwise |
| Uphill (`uphill=True`) | uses $\mathbf D^T$ (kept with $\mathbf D$) | $\mathbf I - \mathbf D^T$ (assembled with the network) |
| Same result | reference | to $10^{-11}$ or better |
| Analogues | Quagmire | IDA (Richardson et al. 2014), goSPL (FGMRES + bjacobi, warm start) |

**goSPL for comparison** (NM6, `examples/Benchmarks_NM/`). goSPL solves the same equation the same way (FGMRES + block-Jacobi, warm start). On a 2.6k-node mesh its flow KSP is only 5 % of the run, while its priority-flood depression filling is 59 %. In both codes the accumulation solve is cheap; the expensive part is what surrounds it: sink routing in goSPL, the network rebuild in quagmire3 (§3).

### 2.7 How the quagmire3 KSP solver differs from IDA

**Same equation, same idea.** IDA (Richardson, Hill & Perron 2014) and quagmire3 both solve $(\mathbf I - \mathbf D)\,\mathbf a = \mathbf v$ (IDA writes $\mathbf W = \mathbf D^T$) with PETSc Krylov iterations, and both rely on a preconditioner to bring the iteration count down from $L$ to a handful. Until 2026-11-29 quagmire3's solver was **IDA's plain version with a cheaper preconditioner** (ILU(0) in mesh order). On one rank it now has the local half of **hybrid IDA**: an exact block solve in flow order (`flow_pc="topological"`, §2.2).

| | IDA (Richardson, Hill & Perron 2014) | quagmire3 `flow_solver="ksp"` |
|---|---|---|
| **Local solve on each rank** | Hybrid IDA walks each partition's rivers in flow order (upstream first): the exact local answer in one O(n) pass | 1 rank: the same exact sweep, vectorised by levels (`src/quagmire3/flow.py`). Several ranks: block Jacobi with ILU(0) in **mesh order** (approximate: it drops fill entries) |
| **What is iterated** | Only a small reduced system for the nodes fed by water crossing partition boundaries, then one more local sweep | The full system for every node, by Richardson iteration |
| **Iterations** | Set only by how many partition boundaries the rivers cross; 1 in serial | 1 in serial; in parallel, boundary crossings (+ ILU(0)'s dropped entries): 7–20 with one receiver, 30–75 with three on 2 ranks |
| **Flow routing** | Single-flow (D8) rasters in the paper | Unstructured triangle or sphere meshes, 1–N receivers with MFD weights |
| **Use case** | Hydrology on a fixed DEM: a single solve per DEM; a warm start is suggested for landscape models | Landscape evolution coupled to underworld3: the network is rebuilt after every height change, and each quantity has its own warm start |
| **Implementation** | Dedicated code with an explicit graph traversal | A standard PETSc KSP and preconditioner on quagmire3's $\mathbf D$; changeable through `quagmire3_flow_` options; falls back to the cascade if it fails |

**What was done, and what is left.** Each rank's nodes are put in flow order (Kahn's algorithm by levels) and its block is solved by one sweep: IDA's local half (§3.4). In serial this takes the KSP to one iteration (B6: 15 → 1 with one receiver, 39 → 1 with three, at 126k nodes; 2–6× faster). In parallel it does not help: on 2 ranks rivers that run along a partition cut cross it again and again, so the exact block solve needs as many iterations as ILU(0) (B7: 8 and ~40), and each of its iterations is a numpy sweep, slower than PETSc's compiled ILU(0). `flow_pc="auto"` therefore uses it on one rank only. What IDA has beyond that is the *reduced system* over the boundary nodes, which avoids repeating full sweeps; it is not implemented. The flow order would also allow an implicit stream-power step (§3.4).

**Does it matter?** Less than the rebuild did. Before §3.4 the accumulation was about 8 % of a rebuild, against 45 % for writing the underworld3 mesh variables and 20 % for the receivers (§3.1). After it, the rebuild is 4–5× cheaper and the accumulation is about a third of what remains (§3.5).

---

## 3. Why the network rebuild was slow in quagmire3, and what changed

Every change of the topography (`set_topography`, `deform_topography`, `_set_height`, each half of a mid-point erosion step, each diffusion step, each pit-filling pass) runs `_rebuild_flow_routing`. Sections 3.1–3.3 describe the rebuild as it was until 2026-11-24; §3.4 lists the changes, now implemented, and §3.5 measures them. The former rebuild:

```
h      ← topography (P1 MeshVariable → graph array, by coordinate permutation)
r_k(i) ← N steepest neighbours of every node     (_build_down_neighbour_arrays)
D_k    ← adjacency matrix of each receiver rank   (_build_adjacency_matrices: CSR assembly + transpose)
D      ← Σ_k diag(w_k) D_k                        (_build_downhill_matrix: weights, diagonalScale, MatAXPY)
A      ← (I − D)⁻¹ · area                         (cumulative_flow: operator + ILU + solve)
S      ← |∇h| at nodes                             (nodal_gradient, area-weighted cell gradients)
write upstream_area, slope (and topography, mask) back into uw3 MeshVariables
```

### 3.1 Where the time went (former code; profiled; rough cone, serial)

| Stage | N = 1, 31.7k nodes | N = 1, 126k nodes | N = 3, 126k nodes |
|---|---|---|---|
| **Write MeshVariables** (graph → uw3 P1 vectors) | 59 ms (50 %) | 189 ms (49 %) | 206 ms (41 %) |
| **Sort neighbours** (receivers) | 24 ms (21 %) | 88 ms (23 %) | 103 ms (20 %) |
| Assemble adjacency matrices + transpose | 2.6 ms (2 %) | 8 ms (2 %) | 29 ms (6 %) |
| Weights + sum into $\mathbf D$ | 5 ms (4 %) | 16 ms (4 %) | 71 ms (14 %) |
| Accumulate area ($\mathbf I-\mathbf D$, ILU setup, solve) | 9 ms (8 %) | 31 ms (8 %) | 38 ms (7 %) |
| Nodal slope | 9 ms (7 %) | 25 ms (6 %) | 27 ms (5 %) |
| Other (halo syncs, graph values, low/outflow points) | 10 ms (8 %) | 30 ms (8 %) | 34 ms (7 %) |
| **Total per height change** | **118 ms** | **387 ms** | **506 ms** |

What fastscapelib and Landlab spend on routing + accumulation at the same size (remeasured 2026-11-29 on the machine of §3.5, next to quagmire3 before and after §3.4):

| Code, ~126k nodes | Route + accumulate per height change |
|---|---|
| quagmire3, N = 1, former rebuild | 330 ms (390 ms on the machine of 2026-11-24) |
| quagmire3, N = 3, former rebuild | 458 ms (470–510 ms) |
| quagmire3, N = 1, rebuild after §3.4 (+ reading `upstream_area`, `slope`) | 65–83 ms (90–109 ms) |
| quagmire3, N = 3, rebuild after §3.4 (+ reading `upstream_area`, `slope`) | 116–128 ms (111–152 ms) |
| fastscapelib `TriMesh`, single flow | 17 ms |
| fastscapelib `TriMesh`, single flow + MST sink resolver | 16 ms |
| fastscapelib `TriMesh`, multiple flow ($S^1$) | 47 ms |
| Landlab raster, D8 (`FlowAccumulator`) | 25 ms |
| Landlab raster, MFD (`FlowAccumulator`) | 576 ms |

![Fig. 4](figures/rebuild_breakdown.png)

*Fig. 4. One network rebuild in quagmire3 after the changes of §3.4 (stages profiled, `upstream_area` and `slope` read after each change), against route + accumulate in fastscapelib (on the quagmire3 triangles) and Landlab (355 × 355 raster), all at ~126k nodes, serial. Regenerated 2026-11-29 by `docs/figures/make_flow_solver_figures.py`.*

### 3.2 The reasons, stage by stage (former code)

1. **Writing results into underworld3 MeshVariables (≈ 40–50 %).**
   - quagmire3 keeps its graph on a cloned PETSc DM with its own P1 section, and copies every result back into uw3 MeshVariables (`topography`, `upstream_area`, `slope`, and `mask` with a sea level) by a coordinate-matched permutation.
   - Each assignment goes through uw3's array callback: `__setitem__` → `_flush_canonical_to_petsc` → `pack_raw_data_to_petsc`. That costs about 63 ms per scalar field of 126k nodes, three times per rebuild.
   - The cost is in the uw3 data layer, not in the flow algorithm. fastscapelib and Landlab write into plain NumPy arrays.
2. **Sorting the neighbours in NumPy (≈ 20 %).**
   - The receivers come from `np.lexsort` over a padded (nodes × max-degree) array.
   - For the steepest rule each rebuild first recomputes every neighbour distance ($\lVert\mathbf x_j - \mathbf x_i\rVert$ for all edges), although the mesh does not move, and a slope array.
   - This creates several large temporaries and a full sort of every row, where $N = 1$ needs only an `argmax`.
   - fastscapelib loops over each node's neighbours in C++, with distances computed once when the grid is built, and keeps the best one or the downslope set.
3. **Rebuilding PETSc matrices from scratch (≈ 6–20 %, growing with N).**
   - For every receiver rank $k$ a new AIJ matrix is created, filled from CSR, transposed, copied, scaled by the weights and added into $\mathbf D$. The MatAXPY calls have different nonzero patterns, so they allocate.
   - The pattern of $\mathbf D$ changes only where receivers change, which is usually a small fraction of the nodes per step, but it is rebuilt entirely.
   - fastscapelib and Landlab store receivers as integer arrays and never form a matrix.
4. **The accumulation itself (≈ 8 %).** This is already fast: B6 and §2. It includes forming $\mathbf I - \mathbf D$ and the ILU(0) factorisation, which are repeated whenever the network changes.
5. **Slope and halo exchanges (≈ 15 %).**
   - The nodal gradient (einsum over triangles) and several `_sync` ghost updates (`localToGlobal`/`globalToLocal`) run every rebuild, even when the caller does not need them.
   - In FastScape the slope of the SPL is computed on the fly along the receiver edge.

### 3.3 How fastscapelib and Landlab do the same job

| Step | quagmire3 | fastscapelib (FastScape) | Landlab |
|---|---|---|---|
| Neighbours, distances | from the DMPlex once; distances recomputed every rebuild (now cached) | precomputed per grid (`neighbors_indices`, `neighbors_distances`) | grid links, precomputed lengths |
| Receivers | NumPy `lexsort` over all neighbours, N steepest/lowest (now N `argmax` passes) | C++ loop: steepest (single) or all downslope (multi, $S^p$) | Cython/NumPy over links: steepest (D8/D4), MFD over links |
| Ordering | none (the matrix holds the graph); now per-rank flow levels for the block solve | **stack / topological order** (DFS from base levels) | stack via Cython `make_ordered_node_array` |
| Accumulation | **solve** $(\mathbf I-\mathbf D)\mathbf a = \mathbf v$ (PETSc KSP, block Jacobi: now an exact flow-order sweep on 1 rank) | one reverse traversal of the stack, O(n) | one reverse traversal (Cython), O(n); slower MFD path |
| Depressions | separate swamp / patch fill calls (not in the step) | in the step: MST or priority-flood resolver | `DepressionFinderAndRouter` or `PriorityFloodFlowRouter` |
| Storage | PETSc AIJ matrices + uw3 MeshVariables | integer receiver/donor arrays + weights | node fields (NumPy) |
| Parallelism | **MPI, distributed** (graph on a 1-cell-overlap DM) | serial (shared memory) | serial |
| Extra work per change | writes to uw3 fields, slope field, halo syncs (now: `topography` and a changed `mask` only; the rest on access) | none | field updates (NumPy) |

**In short.** FastScape and Landlab solve the same equation by putting the nodes in flow order and sweeping once. That is exactly the triangular solve of Fig. 2 (right), with no matrix and no Python in the loop. quagmire3 keeps a distributed matrix formulation because the mesh is distributed over MPI and must couple with underworld3. Upstream sweeps do not parallelise well across ranks: Wallis et al.; IDA §2.4. The price is paid in matrix assembly, in Python-level sorting, and above all in the copies into uw3 fields.

### 3.4 What makes the rebuild cheaper (implemented 2026-11-29)

| Change | Expected (126k nodes, N = 1) | Done in | Measured (126k nodes, serial) |
|---|---|---|---|
| Write MeshVariables straight into the PETSc local vector, bypassing the array callback; skip unchanged fields; `upstream_area` written on access | −150 to −190 ms | `_write_variable` (direct write, cached sub-DM), `upstream_area` / `slope` properties, `refresh_fields()`; `mask` written only when it changes; `_graph_values` of quagmire3's own fields served from cached graph arrays | writes 150–160 ms → 2 ms |
| Cache neighbour distances; `argmax` instead of `lexsort` | −60 to −80 ms | `_build_node_graph` (`_nb_distance`, `_nb_tie`), `_build_down_neighbour_arrays` (N vectorised passes; receivers identical, ties included) | receivers 69 → 22 ms (N = 1), 79 → 43 ms (N = 3) |
| Keep the CSR pattern and update values in place; build $\mathbf I-\mathbf D$ the same way | −10 to −20 ms (more for N = 3) | `_assemble_network`: one CSR assembly of $\mathbf D^T$ and of $\mathbf I-\mathbf D^T$, one transpose; values in place when the receivers are unchanged | matrices 20 → 15 ms (N = 1), 79 → 30 ms (N = 3) |
| Order each rank's nodes topologically so the block solve is exact: "hybrid IDA" | KSP 1–2 iterations + cut crossings | `src/quagmire3/flow.py`, `flow_pc="topological"` (default on 1 rank) | KSP 15–39 → 1 iteration on the B6 dome; drainage area 78 → 34 ms (N = 3) |
| Compute the nodal slope only when a model asks for it | −25 ms | `slope` property; `ErosionDeposition(slope="downstream")`, the default, never asks | −20 ms per rebuild when unused |

Every network is the same as before: the receivers equal a full sort and the downhill matrix equals the former per-receiver assembly, node by node and entry by entry, on 1–4 ranks (B7a, `tests/test_rebuild.py`). Drainage areas agree to $10^{-13}$.

**One thing changes for users.** `sp.upstream_area` and `sp.slope` are now properties that write the MeshVariable when they are read. Expressions built from them and quagmire3's own models see the current values; code that reads the variables through `mesh.vars` (a checkpoint of every variable, say) should call `sp.refresh_fields()` first.

### 3.5 Result

![B7](../examples/Benchmarks/figures_benchmarks/B7_rebuild_cost_np1.png)

*Fig. 5. One rebuild before and after the changes (B7; serial, rough cone; "read fields" is the cost of then reading `upstream_area` and `slope`).*

**Per height change** (B7 and `tests`-style timing runs; same machine for both; times vary by ±15 % between runs):

| | former rebuild | now | + reading `upstream_area` and `slope` |
|---|---|---|---|
| 1 rank, 32k nodes, N = 1 | 82 ms | 15–20 ms (4.0–5.3×) | 21–26 ms |
| 1 rank, 32k nodes, N = 3 | 107 ms | 29–33 ms (3.3–3.7×) | 34–39 ms |
| 1 rank, 126k nodes, N = 1 | 330 ms | 65–83 ms (4.0–5.1×) | 90–109 ms |
| 1 rank, 126k nodes, N = 3 | 458 ms | 116–128 ms (3.6–3.9×) | 140–152 ms |
| 2 ranks, 32k nodes, N = 1 | 43 ms | 10–17 ms (2.5–4.2×) | 15–25 ms |
| 2 ranks, 32k nodes, N = 3 | 63 ms | 23–37 ms (1.7–2.7×) | 29–45 ms |

**Stage by stage** (126k nodes, serial, profiled, fields read after each change):

| Stage | former, N = 1 | now, N = 1 | former, N = 3 | now, N = 3 |
|---|---|---|---|---|
| write MeshVariables | 150 ms | 2 ms | 160 ms | 2 ms |
| receivers | 69 ms | 22 ms | 79 ms | 43 ms |
| matrices | 20 ms | 15 ms | 79 ms | 30 ms |
| drainage area | 23 ms | 23 ms | 78 ms | 34 ms |
| nodal slope | 20 ms | 21 ms (on access) | 23 ms | 20 ms (on access) |
| other (syncs, graph values, low points) | 26 ms | 2 ms | 31 ms | 2 ms |
| **total** | **307 ms** | **85 ms** | **449 ms** | **131 ms** |

**In a run.** The 100 kyr dome erosion of B6c (31,731 nodes, 55 mid-point steps, 440 flow solves) took 22.8 s before and 3.1 s now on one rank (7×): besides the rebuild, every rate evaluation used to read `mask` and the drainage area back from the MeshVariables, and now takes them from cached graph arrays.

**Against fastscapelib.** On this machine fastscapelib routes and accumulates the same 126k-node triangles in 17 ms (single flow) and 47 ms (multiple flow), §3.1. quagmire3 now takes 65–83 ms and 116–128 ms, 2.5–4× more, while staying distributed over MPI and writing underworld3 fields; before it was 10–20×.

**What is left.** The receivers (vectorised argmax over a padded neighbour table) and the numpy level sweep are now the largest stages; both are per-node numpy work that a compiled kernel would cut further. In parallel the accumulation iterations are set by how often rivers cross partition cuts, which only IDA's reduced boundary system or a flow-aware partition would reduce.

---

## References

- Braun, J., Willett, S. D. (2013). *Geomorphology* 180–181, 170–179.
- Moresi, L., Mather, B., Beucher, R. (2018). Localising feedback mechanisms in eroding landscapes.
- Richardson, A., Hill, C. N., Perron, J. T. (2014). IDA. *Water Resources Research* 50, 4110–4130.
- Cordonnier, G., Bovy, B., Braun, J. (2019). *Earth Surface Dynamics* 7, 549–562.
- Barnhart, K. R. et al. (2020). Landlab v2.0. *Earth Surface Dynamics* 8, 379–397.
- goSPL technical guide (flow accumulation: FGMRES + block Jacobi, warm start): gospl.readthedocs.io.
