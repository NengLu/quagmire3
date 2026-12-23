# quagmire3: Quagmire on underworld3 — algorithms, benchmarks, examples, and what changed from Quagmire

*CouplingQuagmire, 2026-11-18. underworld3 `development` (fc67b65) with PETSc 3.25.*

quagmire3 (`CouplingQuagmire/quagmire3/`) rebuilds Quagmire's flow-routing surface (`TopoMesh` + `TriMesh` + `equation_systems`) on underworld3 meshes. It then extends it with:

- a precipitation-driven erosion law;
- coupling to uw3 tectonics;
- new default flow rules and a new flow solver, both justified by the benchmarks.

Further reading:

- `../README.md`: user guide.
- `../examples/2_Benchmarks_Analytic/README.md`: all benchmark tables.
- `Slope_rules_analysis.md`: the slope-rule analysis.
- `IDA_vs_Quagmire.md`: the flow-solver analysis.

---

## 1. Algorithms: Quagmire vs quagmire3

### 1.1 What was ported

| Component | Original Quagmire | quagmire3 (uw3) |
|---|---|---|
| Mesh | stripy / `create_DMPlex*`, own DMs | any uw3 surface mesh (`dim=2`, triangles or quadrilaterals): `Annulus`, `UnstructuredSimplexBox`, `StructuredQuadBox`, `SphericalManifold`, `shell.extract_surface("Upper")` (now in uw3; `quagmire3.extract_surface` is deprecated); point clouds via `DelaunayMesh` / `SphericalDelaunayMesh` |
| Node graph | `construct_natural_neighbour_cloud` from stripy's `lst` (wrong on every convex-hull node, see §5) | edges read from the DMPlex; a 1-cell-overlap clone of `mesh.dm` holds the graph in parallel |
| Fields | Quagmire lazy functions | MeshVariables + sympy expressions (`var.sym[0]`, `uw.function.evaluate`) |
| Nodal area | `_fortran.ntriw` | `quagmire3.ntriw` (same values), `sp.nodal_area` |
| Slope | stripy spline gradient | `sp.slope`: area-weighted nodal gradient, or an L2 projection |
| Hillslope diffusion | explicit `DiffusionEquation` | implicit `uw.systems.Diffusion` via `sp.diffuse(solver, dt)` (§5) |
| Erosion / deposition | `ErosionDepositionEquation` | `quagmire3.ErosionDeposition` (ported), plus `ErosionDepositionPrecipitation`: εPᵈ(PA)ᵐSⁿ, Yuan et al. G deposition, uplift, seasons (Husson et al. 2022, goSPL) |
| Spheres | `sTriMesh` | the same `Quagmire` class on a 2-manifold; sea level as `base_level` |
| Coupling | — | `quagmire3.coupling`: uw3 Stokes ↔ quagmire3, sticky air or ALE, box and sphere |

### 1.2 Flow routing and accumulation

Every node sends its water to $N$ (`downhill_neighbours`) receivers, with weights $w_k \propto S_k^{1/2}$. This defines the sparse downhill matrix $\mathbf D$. Upstream integrals (drainage area, discharge, sediment flux) solve

$$(\mathbf I - \mathbf D)\,\mathbf a = \mathbf v .$$

Three choices changed in quagmire3. The defaults are now slope-based and the new solver; the Quagmire behaviour is still available as an option.

| Choice | Quagmire (option in quagmire3) | quagmire3 default | Evidence |
|---|---|---|---|
| Receivers | `neighbour_rule="height"`: the $N$ **lowest** neighbours | `"slope"`: the $N$ **steepest** (drop / edge length) | B1, B1.2, B3, B5 |
| Slope in stream power | `slope="nodal"`: `sp.slope`, centred P1 gradient | `"downstream"`: drop to the steepest receiver / distance (upwind bed slope) | B4, B5 |
| Solving $(\mathbf I-\mathbf D)\mathbf a=\mathbf v$ | `flow_solver="cascade"`: $\sum_n \mathbf D^n\mathbf v$, one mat-vec per hop of the longest river | `"ksp"`: PETSc Richardson + block Jacobi, warm-started (IDA, Richardson et al. 2014); the block solve is an exact flow-order sweep on one rank, ILU(0) on several (`flow_pc="auto"`) | P1, P2 |

To reproduce Quagmire exactly:

```python
sp = Quagmire(mesh, downhill_neighbours=2, neighbour_rule="height", flow_solver="cascade")
ed = ErosionDepositionPrecipitation(sp, ..., slope="nodal")
```

### 1.3 Why the receiver rule matters (new figure)

![Lowest vs steepest receivers](figures/receiver_rules.png)

*`figures/receiver_rules.png` (`figures/make_receiver_figure.py`).*

- **(a)** On a jittered cone, 21 of 51 nodes get a different receiver. The lowest neighbour is often a long, oblique edge.
- **(b)** On a jittered plane, lowest-neighbour paths zig-zag sideways: 0.9 cells of drift against 0.2, and 3.7 % against 1.7 % extra length.
- **(c)** On a cone, the mean angle between the receiver edge and −∇h is 22.8° (lowest) against 14.6° (steepest).
  - So a directional "downstream" slope along that edge is low by 10.6 % against 4.4 %.
- **(d, e)** On a concentric-ring mesh, lowest-neighbour paths spiral and wander: mean |turn| 41° and 10 % extra length.
  - Steepest-neighbour paths stay near-radial: 10° and 1 %.
- **(f)** The same effect in the benchmark errors.

### 1.4 Why the slope in stream power matters

Stream power advects the topography upstream, like a kinematic wave. The nodal slope is a *centred* difference, and in an explicit step it amplifies short waves. The downstream slope is *upwind*.

In incised channels the nodal slope also measures the valley walls rather than the bed: about twice the bed slope at steady state.

![B5](../examples/2_Benchmarks_Analytic/figures/B5_slope_choices.png)

*B5: slope estimates (5a), stability of explicit stream power against the Courant number (5b), and the steady-state slope–area law (5c).*

- The nodal slope is the more accurate *gradient*: unbiased and first order.
- It is unstable for erosion at every Courant number on a jittered mesh. The downstream slope is stable for C ≤ 1.

---

## 2. Benchmarks against analytic solutions (`examples/2_Benchmarks_Analytic/`)

| | Algorithm tested | Analytic reference | Key result |
|---|---|---|---|
| **B1** | flow accumulation | plane / divergent cone / convergent bowl contour flux | conservation 1e-16; KS distance 0.01–0.05 at dx = 0.025; 2 receivers drift on regular lattices |
| **B1.2** | 1, 2, 3 receivers (SFD vs MFD) | cone wedge catchments; Quagmire- and goSPL-style figures | MFD blurs divides over 1–2.5 cells; sediment budget closes to 1e-12 |
| **B2** | pit filling ("water fill") | spill level 0.032239 (pit on a slope), 0.6 (breached crater) | swamp fill: level error 7e-7 / 5e-4, orders 2–4; patch fill is not a lake fill |
| **B3** | catchment delineation | straight ridges; Voronoi cells | misclassified area 1.36 % → **0.43 %**, 0.52 % → **0.17 %** (lowest → steepest) |
| **B4** | slope, diffusion, stream power, deposition | $\lvert\nabla h\rvert=2r$; sine decay; $h=U\min(t,x/K)$; slope–area law; $D/E=G/(1+G)$ | BDF2 order 2.02 after the `sp.diffuse` fix; downstream slope stable (order 0.96); law to 1e-4; $D/E$ to 1e-15 |
| **B5** | slope and receiver choices | as above | nodal slope unstable at every Courant number; downstream stable to C = 1 |
| **P1** | flow solver | KSP vs cascade (same equations) | agree to ≤1e-11; 4–30× faster per solve; one KSP iteration with the topological block solve (1 rank) |
| **P2** | network rebuild | former implementation (same receivers and matrix) | identical networks; rebuild 3.5–5× cheaper (1 rank), 2–2.5× (2 ranks); 100 kyr P1 run 22.8 s → 3.1 s |

### 2.1 Flow accumulation and neighbours (B1, B1.2)

![B1 cumulative flux](../examples/2_Benchmarks_Analytic/figures/B1_cumulative_flux.png)

*B1: cumulative flux across a contour against the analytic one, for the plane, cone and bowl.*

![B1.2 sombrero](../examples/2_Benchmarks_Analytic/figures/B1.2_sombrero_neighbours.png)

*B1.2: Quagmire's crenulated sombrero with 1, 2 and 3 receivers. Top: upstream area by catchment. Bottom: the share of each node's water leaving through five rim sectors ("fuzzy catchments").*

![B1.2 landscape](../examples/2_Benchmarks_Analytic/figures/B1.2_landscape_neighbours.png)

*B1.2: 100 kyr of stream-power erosion of a dome (goSPL-style comparison). (a) relief; (b) flow accumulation at 20 and 50 kyr; (c) erosion.*

- **SFD** gives narrow channels: maximum erosion 568 m.
- **MFD** gives wider valleys: 445 / 547 m with 2 / 3 receivers, and 4–7 % more total erosion.

### 2.2 Water fill and catchments (B2, B3)

![B2 lakes](../examples/2_Benchmarks_Analytic/figures/B2_lakes.png)

*B2: swamp-filled lakes against the analytic spill level (black contour). Sections show that patch fill leaves the pit.*

| Swamp fill, dx = 0.01 | level error | area error | volume error |
|---|---|---|---|
| A: pit on a slope | 7e-7 | 0.4 % | < 0.1 % |
| B: breached crater | 5e-4 | 0.0 % | 0.1 % |

![B3 catchments](../examples/2_Benchmarks_Analytic/figures/B3_catchments.png)

*B3: catchment labels against the analytic divides (dashed). Misclassified nodes are circled.*

### 2.3 Surface processes (B4)

![B4](../examples/2_Benchmarks_Analytic/figures/B4_surface_processes.png)

| Test | Result |
|---|---|
| nodal slope on a paraboloid | first order (0.97) |
| diffusion, backward Euler / BDF2 | order 0.93 / **2.02** in dt (BDF2 stalled at −0.26 before the `sp.diffuse` fix) |
| kinematic wave, $m = 0$ | nodal slope unstable at dx = 0.01; downstream slope stable, order 0.96 |
| steady state, $m = 1/2$ | slope–area law to 1e-4 (downstream); nodal unstable in ~15 steps |
| Yuan deposition | $D/E = G/(1+G)$ to 1e-15 |

### 2.4 Flow solver (P1)

![P1](../examples/6_Performance/figures/P1_flow_solver_np1.png)

**Drainage area, one receiver, 1 rank:**

| nodes | cascade mat-vecs | KSP its | cascade | KSP |
|---|---|---|---|---|
| 8,012 | 72 | 5 | 3.5 ms | 0.8 ms |
| 31,731 | 124 | 8 | 27 ms | 4.7 ms |
| 126,294 | 218 | 15 | 254 ms | 31 ms |
| 257,612 | 319 | 22 | 835 ms | 97 ms |

With three receivers ILU(0) needs 25–51 iterations; the exact flow-order block solve (default on one rank since 2026-11-29) needs 1 at every size: 17 ms instead of 74 ms at 126k nodes (P1, rerun 2026-11-29).

**100 kyr landscape run, 31,731 nodes.**

| | time in `cumulative_flow` | whole run |
|---|---|---|
| 1 rank: cascade → KSP (2026-11-18, former rebuild) | 18.3 s → 2.8 s | 44.8 s → 29.0 s |
| 2 ranks: cascade → KSP (2026-11-18, former rebuild) | 9.1 s → 1.7 s | 23.8 s → 15.6 s |
| 1 rank, after the rebuild changes (2026-11-29, P2) | 1.8 s | 3.1–3.4 s (22.8 s with the former rebuild on the same machine) |

The heights are identical to 1e-12 m.

### 2.5 Network rebuild (P2)

![P2](../examples/6_Performance/figures/P2_rebuild_cost_np1.png)

The changes listed in `docs/Flow_solver_KSP_vs_cascade.md` §3.4: direct writes into the MeshVariables' PETSc vectors, cached neighbour distances and `argmax` receivers, one CSR assembly of the downhill matrix (in place when the receivers are unchanged), the exact block solve, and `upstream_area` / `slope` filled when read. The networks are identical to before.

| | former rebuild | now |
|---|---|---|
| 126k nodes, one receiver | 330 ms | 65–83 ms |
| 126k nodes, three receivers | 458 ms | 116–128 ms |
| 2 ranks, 32k nodes, one / three receivers | 43 / 63 ms | 10–17 / 23–32 ms |

---

## 3. Examples ported and added

| Folder | Content | Status |
|---|---|---|
| `examples/1_Tutorials/` (T1–T3, T5) | Quagmire Ex2–Ex9, regrouped as T1.1–T3.5: topography meshes; upstream integrals; multiple downhill pathways; pit filling; catchments; linear and non-linear diffusion; erosion–deposition; landscape evolution | ported; T3.2 (Ex7a) now implements the non-linear model it describes; T3.3 (Ex8) ξ–q law corrected |
| | **new** T1.4–T1.6 (Ex10–Ex12): a made-up planet and the Earth (ETOPO1) on `SphericalManifold` and on a `SphericalShell` surface | new |
| `examples/5_WorkedExamples/` | Quagmire W1–W7: NZ, Australia, Tasmania (9″ GA DEM, about 1.2 M points), catchments in 3 projections, global models, spherical Australia, stored meshes, diffusion | all 12 run as scripts at reduced size |
| `examples/WIP/` | `ErosionDepositionPrecipitation`: Australia monsoon landscapes (the Ex8P tutorial is now T3.4) | new |
| `examples/1_Tutorials/T4_Coupling/` | uw3 Stokes + quagmire3: 3-D box (T4.1) and spherical shell (T4.2), sticky air | new |
| `examples/2_Benchmarks_Analytic/`, `3_Benchmarks_Numerical/`, `6_Performance/` | B1–B5, N1–N5, P1–P3 | new |

**Monsoon study** (`WIP/Australia-Monsoon-Landscapes`, run with the old nodal/height rules):

- **No monsoon:** north-coast sediment delivery falls to 12–15 % of present.
- **1.5× monsoon:** +45–50 %.
- **East and south coasts:** change by < 6 %.

*Coupling Ex1: surface change of the 3-D box coupled with quagmire3 (uplift over a buoyant body, erosion and deposition).*

*Coupling T4.2: final surface on the spherical shell, with sea level as base level.*


## 4. Tests

`scripts/test.sh --p 2` runs every test file in its own process, then again on 2 ranks. Every test checks a closed-form, analytic or conservation baseline and has an underworld3 level and tier; the docstring of `tests/conftest.py` lists what each file covers.

**Against the original Quagmire.**

- **Same points and same neighbour graph:** upstream area, upstream integrals and the smoothing operators agree to 1e-7. The remaining difference is Quagmire's float32 coordinates.
- **Parallel:** upstream area on 2–3 ranks matches serial to 1e-16.

---

## 5. Problems found in the original Quagmire (and in uw3), fixed in quagmire3

| Problem | Effect | quagmire3 |
|---|---|---|
| wrong neighbours on every convex-hull node (`construct_natural_neighbour_cloud`) | outflow moved from 10 to 22 nodes; max upstream area changed by 27–55 % (Ex2) | edges from the DMPlex |
| `low_points_swamp_fill` starts the fill at 0 | lifts every node below 0 (the sea) to 0; W1b never converged | starts from −∞ |
| `cumulative_flow` never stops on a zero input; flood fill uses an undefined `i`; patch fill divides by zero; `_uphill_smoothing` returns a Vec | crashes or hangs | fixed |
| `time_integration` omits the efficiency and does not rebuild the network at the half step | wrong erosion | fixed |
| local-equilibrium deposition `∫up ε dA` (a rate times an area) | not mass conserving | ported unchanged, flagged |
| lowest-neighbour receivers | zig-zag and spiral flow paths, divides misplaced (§1.3) | steepest-neighbour default |
| centred nodal slope in explicit stream power | unstable (B4, B5) | downstream-slope default |
| cascade flow accumulation | iterations grow with the longest river | KSP default (P1); exact flow-order block solve (P1, P2) |
| uw3 `Diffusion` restarts from its stored history | erosion between solves silently undone in every LEM loop | `sp.diffuse`; BDF2 kept second order |

**Open items.**

- Hybrid IDA's reduced boundary system (the flow-ordered local solve is in; in parallel the iterations are set by partition crossings).
- The Yuan sediment-flux sweep could use the same KSP.
- Building a 258k-node surface on 2 ranks is slow (`mesh_from_points` and the graph build).
- An unbiased upwind slope (D∞-type).
- Re-check calibrated erodibilities and re-run the old notebook outputs with the new defaults.
