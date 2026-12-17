# quagmire3 compared with other landscape evolution models

*CouplingQuagmire / quagmire3, 2026-11-23.*

This compares quagmire3 (Quagmire on underworld3) with four widely used landscape evolution models (LEMs): Badlands, goSPL, FastScape and Landlab. It covers what each can model and how each does it numerically.

**Sources.**

- **quagmire3:** our code and benchmarks (`../Benchmarks/`, `docs/`).
- **Other codes:** their papers and documentation (listed at the end).
- **Run side by side:** fastscapelib 0.3.0 and Landlab 2.11 (NM1–NM5), and goSPL 2026.7 (NM6 on the plane, NM7 on a sphere), all installed with pip into the uw3 environment. See `README.md` in this folder.
- **Not run:** Badlands. It needs its own Fortran/PETSc (or Docker) build, so it is compared from its papers and documentation.

## 1. The codes at a glance

| | **quagmire3** (this repo) | **Quagmire** (original) | **Badlands** | **goSPL** | **FastScape** (Fortran lib, fastscapelib, `fastscape` xsimlab) | **Landlab** |
|---|---|---|---|---|---|---|
| Authors | port of Moresi, Mather, Beucher | Mather, Moresi, Beucher et al. | Salles et al. (2016, 2018) | Salles et al. (2020–) | Braun & Willett (2013); Yuan et al. (2019); Bovy et al. | Hobley, Barnhart, Tucker et al. (2017, 2020) |
| Language | Python + PETSc (petsc4py), on underworld3 | Python + PETSc, stripy | Fortran / C + Python | Python + PETSc (Cython/Fortran kernels) | Fortran; C++ (fastscapelib) + Python | Python (+ Cython) |
| Parallelism | MPI (PETSc DMPlex, distributed graph) | MPI (PETSc) | MPI (Zoltan / METIS partitions) | MPI (PETSc) | serial (shared memory) | serial |
| Mesh | any uw3 2-D mesh: unstructured triangles, quads, point clouds; **2-manifolds in 3-D (sphere, shell surfaces)** | Delaunay (stripy), sphere | TIN from a regular grid (Delaunay–Voronoi) | unstructured, **global spherical** or regional 2-D | raster (D8); fastscapelib also `TriMesh`, `HealpixGrid` | raster, hex, Voronoi, radial, network grids |
| Typical size | 10⁴–10⁶ nodes, many ranks | same | 10⁵–10⁶ | 10⁶–10⁷ (global, 5–100 km) | 10⁶ (serial) | 10⁴–10⁶ |

## 2. Methods

### 2.1 Flow routing and drainage area

| | **quagmire3** | Quagmire | Badlands | goSPL | FastScape | Landlab |
|---|---|---|---|---|---|---|
| Receivers | $N$ = 1–$k$ **steepest** neighbours (`neighbour_rule="slope"`, default) or lowest (`"height"`) | $N$ lowest neighbours | single, steepest descent | MFD, 1–6 directions weighted by slope | D8 (single); fastscapelib also MFD over all lower neighbours, $S^p$ weights | D8/D4, steepest, MFD, D∞ (`FlowAccumulator`) |
| MFD weights | $S^{1/2}$ | $S^{1/2}$ | — | ∝ slope | $S^p$ (`MultiFlowRouter(slope_exp)`) | proportional to slope |
| Accumulation | **implicit**: $(\mathbf I-\mathbf D)\mathbf a=\mathbf v$, PETSc Richardson + block Jacobi (exact flow-order block solve on one rank, ILU(0) on several), warm start (`flow_solver="ksp"`); or Quagmire's cascade $\sum\mathbf D^n\mathbf v$ | cascade $\sum\mathbf D^n\mathbf v$ | stack order (Braun & Willett) | **implicit IDA**: $W q = b$, FGMRES + block Jacobi, previous solution as guess | stack / topological traversal, O(n) | stack (D8) or topological order (MFD) |
| Depressions | swamp fill and local patch fill (explicit calls); **no in-step sink routing** in the erosion models | same | Planchon & Darboux (`fillH`); lakes fill with sediment | parallel priority flood (Barnes), lake volume, spill node | MST sink resolver (Cordonnier et al. 2019) or priority flood, routed **inside** each step | `DepressionFinderAndRouter`, `PriorityFloodFlowRouter` |
| Catchments | `catchments()` along the steepest tree; fuzzy fractions $f = \mathbf D^T f$ (benchmarks) | uphill propagation | catchment IDs, χ | basin IDs | `basins()` | `ChannelProfiler`, watershed tools |

### 2.2 Processes

| | **quagmire3** | Badlands | goSPL | FastScape | Landlab |
|---|---|---|---|---|---|
| Stream-power incision $E=\kappa P^d (PA)^m S^n$ | yes (`ErosionDepositionPrecipitation`, Husson et al. 2022 form) | yes, detachment-limited | yes (`spl`, `nlSPL`, `soilSPL`) | yes | yes (`FastscapeEroder`, `StreamPowerEroder`) |
| Slope in the incision law | **upwind bed slope** to the steepest receiver (default) or the nodal P1 gradient (Quagmire) | to the receiver | to the receivers (implicit) | to the receiver | to the receiver |
| Time integration of incision | **explicit** mid-point (RK2), CFL-limited | explicit | **implicit** (PETSc Richardson / bjacobi) | **implicit**, O(n) (Braun & Willett); Newton for $n\neq1$ | implicit (`FastscapeEroder`) or explicit |
| Deposition | Yuan et al. (2019) $G$, Jacobi sweeps; Quagmire's local-equilibrium and transport-limited laws (ported, flagged) | transport- / under-capacity, sediment-flux-dependent laws (Tucker; Turowski; saltation–abrasion) | Yuan-type $G'$ (capped at 0.99); transport-limited option | Yuan et al. (2019) $G$ (Fortran / xsimlab) | `ErosionDeposition` (Davy & Lague $v_s$), `SPACE` (bedrock + sediment) |
| Hillslope diffusion | linear, **implicit FE** (`uw.systems.Diffusion`, BDF1/2; κ(∇h) possible: Tutorial Ex7a) | linear and non-linear, slope failure | linear (implicit FV), non-linear (Ganti; $q=-DS^n$) | linear, ADI (implicit) | linear, Taylor non-linear, depth-dependent |
| Marine / lakes | water and sediment stop at sea level (`base_level`) | marine diffusion, deltas, hyperpycnal, waves, carbonates | non-linear marine diffusion, two lithologies | marine two-lithology diffusion (Yuan et al. 2019b) | limited (`SimpleSubmarineDiffuser`) |
| Stratigraphy | — | yes (layers, porosity) | yes (porosity, compaction, dual lithology) | marine layers (xsimlab models) | `LithoLayers` |
| Flexure | — | gFlex | FE thin plate (2-D), spherical harmonics (global) | yes (Fortran lib) | `Flexure`, `Flexure1D` |
| Climate | precipitation fields, P(t), **seasonal averaging** | orographic precipitation, sea level | precipitation maps, sea level | orographic precipitation (xsimlab) | `PrecipitationDistribution`, orographic components |
| Horizontal tectonics | **semi-Lagrangian advection** of the surface by the uw3 Stokes velocity (`quagmire3.coupling`) | 3-D displacements (Thieulot et al. 2014) | upwind / IIOE (2-D), semi-Lagrangian (global) | advection (Fortran lib) | — |

### 2.3 Coupling to geodynamics

| | Coupling |
|---|---|
| **quagmire3** | **In memory, inside the same MPI job as underworld3.** Stokes velocity → surface (semi-Lagrangian), erosion/deposition → sticky-air material swap or ALE surface. Box and **sphere**; partition-independent transfers (`quagmire3.coupling`, tests A–H). |
| Badlands | coupled with Underworld 2 (UWGeodynamics, file/in-memory exchange of displacements and heights) |
| goSPL | driven by plate reconstructions (gplates displacements); couplings to geodynamic codes via files |
| FastScape | ASPECT–FastScape (Neuharth et al. 2022) and DOUAR couplings: the library is called from the geodynamic code |
| Landlab | component framework (BMI); coupling by user scripts |

## 3. What the side-by-side runs show (`README.md` here)

| Case | Compared | Result |
|---|---|---|
| **NM1** flow routing on identical triangles | quagmire3 vs fastscapelib `TriMesh` | single-flow receivers **identical node by node**; MFD accuracy similar (quagmire3 3 receivers ≈ fastscapelib all-neighbours); quagmire3 accumulation (KSP) about as fast as fastscapelib's traversal; the quagmire3 network rebuild was ~30× costlier, now ~2× (42 vs 23 ms at 126k nodes, after the changes of 2026-11-29) |
| **NM2** uplift–erosion steady state (Braun & Willett 2013) | quagmire3 vs fastscapelib (raster D8 and quagmire3 mesh) | $k_s$ = 49.8–50.1 (exact 50), θ = 0.400 in all; max height 1898–1945 m; 3902 explicit quagmire3 steps (158 s; 1300 s before the faster rebuild) vs 1000 implicit (1.0–1.3 s) |
| **NM3** uplift + linear diffusion | quagmire3 FE vs fastscapelib ADI vs analytic series | both within 0.5 % of the analytic solution; fastscapelib error set by Δt (3.4e-3 → 3.8e-4 with 16× smaller Δt), quagmire3 by dx (4.7e-3 → 1.2e-3) |
| **NM4** escarpment retreat | quagmire3 vs fastscapelib on identical triangles | escarpment at 8.8 / 46.3 / 99.1 km (quagmire3) vs 8.7 / 44.9 / 98.3 km (fastscapelib) at 2 / 5 / 10 Myr; only after quagmire3's pits are filled (otherwise half the retreat); 0.4 s vs 35 s (311 s before the faster rebuild) |
| **NM5** erosion–deposition with $G$ | quagmire3 vs Landlab `ErosionDeposition` vs analytic $(1+G)$ | both satisfy $K A^m S = (1+G)U$ node by node (≤6e-6); $G \equiv v_s$; relief grows ≈ 1 + G |
| **NM6** goSPL on the quagmire3 triangles | quagmire3 vs goSPL (1 and 6 receivers) vs fastscapelib | steady state: median $K A^m S/U$ = 1.003 (goSPL) vs 1.000 (quagmire3), goSPL relief ~10 % higher; escarpment at 8.1 / 44.7 / 97.2 km (goSPL), 8.6 / 44.9 / 98.7 (fastscapelib), 8.8 / 46.3 / 99.1 (quagmire3); $G=1$ ratio 1.985 vs 2.000; goSPL 7 s vs quagmire3 15–35 s (serial; 66–311 s before the faster rebuild) |
| **NM7** goSPL on a sphere (12k nodes, two continents) | quagmire3 vs goSPL on the same spherical triangles | routing: discharge = area to 0.02 %, all water leaves at the coast in both; inland channels obey $K A^m S/U = 1$ to 0.1 % in both; goSPL's river mouths are steeper by $1 + K A^m\Delta t/\Delta x$ (a time-step effect: 1.60 at 20 kyr, 1.16 at 5 kyr), so its continents are ~5 % higher; goSPL 11 s vs quagmire3 32 s (229 s before the faster rebuild) |

**goSPL cost profile (NM6a, 51² nodes, 1000 implicit steps, 7.1 s).** Flow is 77 % of the run, and most of it is depression handling, not the linear solve:

| phase | time | share |
|---|---|---|
| priority-flood fill (`flow_fill`) | 4.19 s | 59 % |
| flow directions (`flow_dir`) | 0.93 s | 13 % |
| pit graph (`flow_pitgraph`) | 0.59 s | 8 % |
| accumulation KSP (`flow_ksp`) | 0.33 s | 5 % |
| implicit SPL erosion | 1.14 s | 16 % |
| forcing (uplift, rain) | 0.42 s | 6 % |

The accumulation KSP that quagmire3 shares with goSPL is cheap in both codes; goSPL pays for sink routing each step, quagmire3 for rebuilding its neighbour ordering and matrices (`docs/Flow_solver_KSP_vs_cascade.md`; 4–10× cheaper since 2026-11-29).

## 4. Where quagmire3 stands

**Strengths.**

- **Mesh and geometry.** Any underworld3 surface mesh, including spheres and the surface of a 3-D shell, distributed over MPI. Badlands and Landlab are regional; goSPL is global and unstructured (NM6 and NM7 run it on the quagmire3 triangles, NM7 on a sphere) but is not coupled in memory to a Stokes solver; FastScape is serial and raster-first.
- **Coupling.** In-memory, two-way coupling with underworld3 Stokes, box and sphere, sticky air or ALE. This is the main reason quagmire3 exists.
- **Flow accumulation.** The same implicit, warm-started PETSc formulation as IDA and goSPL. Its single-flow routing matches fastscapelib node by node (NM1).
- **Verification.** Analytic benchmarks B1–B6 and NM1–NM7, plus tests on 1–4 ranks.
- **underworld3 integration.** Fields are MeshVariables and sympy expressions, so erosion laws, precipitation and diffusivities can be any expression of model fields.

**Gaps, compared with the other codes.**

1. **Explicit incision.** FastScape, goSPL and Landlab's `FastscapeEroder` solve stream power implicitly (Braun & Willett), with steps limited only by accuracy. quagmire3's explicit upwind step is CFL-limited, $K A^m \Delta t \lesssim \Delta x$. NM2, NM4 and NM6 show the cost: goSPL takes 1000 implicit steps in 7 s where quagmire3 takes 1676 explicit steps in 15 s on the same mesh (66 s before the faster rebuild of 2026-11-29).
2. **No sink routing inside the erosion step.** FastScape (MST) and goSPL (priority flood) route water across depressions every step. In quagmire3 pits are sinks unless the user fills them (swamp fill). NM4 shows that an unfilled noisy plateau retreats about half as fast. The coupling adapter's `fill_pits="routing"` mode covers this.
3. **Rebuild cost.** Re-sorting neighbours, reassembling matrices and writing underworld3 fields after every height change dominated quagmire3's run time (NM1, B6). Since 2026-11-29 the rebuild is 4–10× cheaper (cached distances, `argmax` receivers, one CSR assembly updated in place, direct writes, fields filled on access, an exact flow-order block solve; B7), and whole runs are 4–9× faster (NM2 1300 → 158 s, NM4 311 → 35 s, NM7 229 → 32 s). It is still 2–4× fastscapelib's compiled route + accumulate.
4. **Missing processes:**
   - marine sedimentation and stratigraphy (Badlands, goSPL, FastScape);
   - flexure (all four);
   - non-linear hillslope diffusion as a ready model (Badlands, goSPL, Landlab);
   - orographic precipitation (Badlands, FastScape, Landlab);
   - SPACE-type bedrock + alluvium models (Landlab).
5. **Performance per core.** In serial, the C++ fastscapelib kernels are faster than quagmire3. quagmire3's strength is distributed meshes coupled to Stokes, not single-core speed.

**Natural next steps (from these comparisons).**

- **Implicit stack solve.** An implicit (Braun & Willett / goSPL-style) solve for the stream-power step, using the same PETSc matrices as the flow solver.
- **Priority-flood sink routing.** Route across depressions inside the flow update (goSPL's parallel three-phase scheme fits quagmire3's PETSc layout).
- **Faster rebuilds.** Done (2026-11-29, `docs/Flow_solver_KSP_vs_cascade.md` §3.4–3.5). What is left is per-node numpy work (receivers, the level sweep) that a compiled kernel would cut further.
- **Missing processes.** Marine diffusion and flexure, following goSPL's PETSc formulations.

## References

- Barnes, R., Lehman, C., Mulla, D. (2014). Priority-flood. *Computers & Geosciences* 62, 117–127.
- Barnhart, K. R. et al. (2020). Landlab v2.0. *Earth Surface Dynamics* 8, 379–397.
- Braun, J., Willett, S. D. (2013). A very efficient O(n), implicit and parallel method to solve the stream power equation. *Geomorphology* 180–181, 170–179.
- Cordonnier, G., Bovy, B., Braun, J. (2019). A versatile, linear complexity algorithm for flow routing in topographies with depressions. *Earth Surface Dynamics* 7, 549–562.
- Davy, P., Lague, D. (2009). Fluvial erosion/transport equation of landscape evolution models revisited. *JGR* 114, F03007.
- Hobley, D. E. J. et al. (2017). Creative computing with Landlab. *Earth Surface Dynamics* 5, 21–46.
- Mather, B., Moresi, L., Beucher, R. et al. Quagmire. github.com/underworldcode/quagmire.
- Moresi, L., Mather, B., Beucher, R. (2018). Localising feedback mechanisms in eroding landscapes.
- Neuharth, D. et al. (2022). Evolution of rift systems and their fault networks in response to surface processes. *Tectonics* (ASPECT–FastScape).
- Richardson, A., Hill, C. N., Perron, J. T. (2014). IDA: an implicit, parallelizable method for calculating drainage area. *Water Resources Research* 50, 4110–4130.
- Salles, T., Hardiman, L. (2016). Badlands: an open-source, flexible and parallel framework to study landscape dynamics. *Computers & Geosciences* 91, 77–89.
- Salles, T. et al. (2020). goSPL: global scalable paleo landscape evolution. *JOSS* 5(56), 2804. Technical guide: gospl.readthedocs.io.
- Yuan, X. P., Braun, J., Guerit, L., Rouby, D., Cordonnier, G. (2019). A new efficient method to solve the stream power law model taking into account sediment deposition. *JGR Earth Surface* 124, 1346–1365.
- fastscapelib documentation: fastscapelib.readthedocs.io. Badlands documentation: badlands.readthedocs.io.
