# Benchmarks_NM — uwsp against other landscape evolution models

**What this folder does.** It reproduces standard experiments from FastScape, goSPL and Landlab with uwsp, and runs the reference codes side by side where they can be installed:

- **fastscapelib 0.3** (the C++/Python FastScape library);
- **Landlab 2.11**;
- **goSPL 2026.7** (Salles et al. 2020; global PETSc LEM).

```bash
pip install fastscapelib landlab gospl  # into the uw3 environment
cd examples/Benchmarks_NM
python NM1-FlowRouting-vs-Fastscapelib.py   # ~3 min
python NM2-UpliftErosion-SteadyState.py     # ~25 min (uwsp explicit run to 20 Myr)
python NM3-HillslopeDiffusion-Uplift.py     # ~5 min
python NM4-EscarpmentRetreat.py             # ~6 min
python NM5-ErosionDeposition-G.py           # ~20 min
python NM6-goSPL.py                         # ~15 min (goSPL inputs/outputs in NM6_work/)
```

- **Serial only.** The reference codes run on one process, and the comparisons map nodes one to one.
- **Outputs.** Figures go to `figures_nm/`.
- **Helpers.** `nm_utils.py` builds uwsp and fastscapelib (`TriMesh`) on the same triangles, maps raster nodes, and fills pits.
- **Methods comparison.** `LEM_comparison.md` compares uwsp with Badlands, goSPL, FastScape and Landlab, function by function and method by method.

| Case | Reproduces | Codes | Reference |
|---|---|---|---|
| NM1 | flow routing and accumulation | uwsp, fastscapelib (same triangles) | each other; analytic cone (B1) |
| NM2 | uplift vs stream power to steady state (Braun & Willett 2013, the FastScape demo) | uwsp, fastscapelib raster D8, fastscapelib on the uwsp mesh | slope–area law $S=(U/K)A^{-m}$ |
| NM3 | uplift + linear hillslope diffusion | uwsp FE, fastscapelib ADI | analytic double sine series |
| NM4 | escarpment retreat (passive margin) | uwsp, fastscapelib on the same mesh | each other |
| NM5 | erosion–deposition with $G$ (Yuan et al. 2019; Davy & Lague 2009) | uwsp, Landlab `ErosionDeposition` | $S=(1+G)(U/K)A^{-m}$ |
| NM6 | goSPL side by side: steady state, escarpment, deposition $G$ | uwsp, goSPL (same triangles), fastscapelib | slope–area law; each other; $(1+G)$ |

## NM1 — flow routing on identical triangles

![NM1](figures_nm/NM1_routing.png)

**Receivers.** With single-flow routing the steepest-descent receivers of uwsp (`neighbour_rule="slope"`) and fastscapelib (`SingleFlowRouter`) are identical at every interior node of a cone and a rough cone. On the sombrero a few near-ties differ, by at most 3 upstream nodes.

**Drainage areas.** They differ only by each code's own node area (median < 1 %).

**Accuracy against the analytic cone** (KS distance, dx = 0.0125):

| Routing | KS distance |
|---|---|
| SFD, both codes | 0.019 |
| uwsp, 3 receivers | 0.010 |
| fastscapelib MFD, $S^{0.5}$ | 0.013 |
| fastscapelib MFD, $S^1$ | 0.012 |

**Cost per call:**

| nodes | uwsp rebuild | uwsp accumulation (KSP) | fastscapelib route + accumulate |
|---|---|---|---|
| 8,012 | 26 ms | 0.75 ms | 0.92 ms |
| 126,294 | 426 ms | 13.8 ms | 32.7 ms |

## NM2 — uplift and erosion to steady state

![NM2](figures_nm/NM2_steady_state.png)

**Setup.** A 100 km square, U = 1 mm/yr, K = 2e-5, m = 0.4, n = 1, 101 × 101 nodes, 20 Myr.

| Run | $k_s$ (exact 50.0) | θ (exact 0.4) | max h | mean h | steps | wall time |
|---|---|---|---|---|---|---|
| fastscapelib, raster D8, implicit 20 kyr | 50.0 | 0.400 | 1923 m | 734 m | 1000 | 1.5 s |
| fastscapelib, uwsp triangles, implicit | 50.1 | 0.400 | 1898 m | 732 m | 1000 | 1.8 s |
| uwsp, explicit (½ estimate_dt) | 49.8 | 0.400 | 1945 m | 740 m | 3902 | 1300 s |

- **Same steady state.** All three runs reach the analytic one, with the same hypsometry and relief within 2.5 %.
- **Different cost.** uwsp's explicit, CFL-limited steps and network rebuilds cost about 1000× the wall time of fastscapelib's implicit O(n) kernel.

## NM3 — uplift with linear hillslope diffusion

![NM3](figures_nm/NM3_diffusion_uplift.png)

Maximum error relative to the steady maximum height, Δt = τ/100:

| nodes per side | fastscapelib ADI, t = τ/2 | fastscapelib ADI, t = 3τ | uwsp FE, t = τ/2 | uwsp FE, t = 3τ |
|---|---|---|---|---|
| 26 | 3.8e-3 | 4.6e-3 | 4.7e-3 | 6.3e-3 |
| 51 | 3.4e-3 | 3.6e-3 | 1.8e-3 | 2.2e-3 |
| 101 | 3.4e-3 | 3.5e-3 | 1.4e-3 | 1.2e-3 |

- **fastscapelib:** its error comes from the time step. It falls to 1.0e-3 with Δt = τ/400 and to 3.8e-4 with τ/1600.
- **uwsp:** its error converges with dx.
- **Cost:** for 101² nodes and 300 steps, 0.15 s against 160 s.

## NM4 — escarpment retreat

![NM4 maps](figures_nm/NM4_escarpment_maps.png)
![NM4](figures_nm/NM4_escarpment_retreat.png)

**Setup.**

- A 1000 m plateau, 100 × 50 km, with a coast at x = 0.
- Stream power with K = 5e-6, m = 0.4, n = 1, no uplift.
- Both codes on the same triangles, starting from the same swamp-filled surface.

| | 2 Myr | 5 Myr | 10 Myr | steps | wall time |
|---|---|---|---|---|---|
| escarpment, fastscapelib Δt = 20 kyr | 8.6 km | 44.9 km | 98.7 km | 500 | 0.5 s |
| escarpment, fastscapelib Δt = 2 kyr | 8.7 km | 44.9 km | 98.3 km | 5000 | 5.1 s |
| escarpment, uwsp | 8.8 km | 46.3 km | 99.1 km | 394 | 311 s |
| eroded volume (1e12 m³), fastscapelib 2 kyr / uwsp | 0.690 / 0.660 | 2.615 / 2.564 | 4.815 / 4.815 | | |

**Lesson: fill the pits.** Without filling the plateau's 1 m noise pits, uwsp retreated only half as far at 2 Myr. fastscapelib routes across depressions inside every step (`MSTSinkResolver`); uwsp's erosion models do not. Here pits are swamp-filled after each uwsp step.

## NM5 — erosion–deposition with G (FastScape/goSPL) vs v_s (Landlab)

![NM5](figures_nm/NM5_erosion_deposition.png)

| Code | G (= v_s) | median $\lvert K A^m S/((1+G)U) - 1\rvert$ | max h / max h(G=0) | time to steady | wall time |
|---|---|---|---|---|---|
| uwsp | 0 / 1 / 3 | 2e-15 / 2e-7 / 2e-6 | 1 / 2.04 / 4.23 | 5.1 / 8.9 / 17.1 Myr | 180–470 s |
| Landlab | 0 / 1 / 3 | 1e-6 / 6e-6 / 5e-6 | 1 / 2.20 / 4.06 | 3.2 / 6.4 / 15.0 Myr | 21 s |

- **Same law.** Both satisfy the steady state of Yuan et al. (2019) node by node, which confirms that FastScape/goSPL's $G$ and Landlab's $v_s$ are the same parameter for unit runoff.
- **Fit scatter.** Landlab's D8 slope–area cloud has a few large-area nodes below the law (diagonal slopes), which biases a least-squares fit of $k_s$, θ.

## NM6 — goSPL on the uwsp triangles

goSPL reads the uwsp mesh (`sp.coords`, `sp.simplices`) from an `.npz`, so all three codes work on the same nodes. goSPL is driven by a YAML file (`NM6_work/<case>.yml`): implicit SPL, FGMRES flow KSP, priority-flood depressions, and boundary edges set by `bc` (`f` fixed, `w` wall).

![NM6](figures_nm/NM6_gospl.png)

**6a. Steady state** (51², 100 km, $U$ = 1 mm/yr, $K$ = 2e-5, $m$ = 0.4, 20 Myr). The law is checked node by node with the steepest slope and single-flow area on the uwsp mesh.

| Run | median $K A^m S/U$ | 10–90 % | max h | mean h | steps | wall |
|---|---|---|---|---|---|---|
| goSPL, 1 receiver | 1.003 | 0.993–1.055 | 1839 m | 731 m | 1000 | 7.1 s |
| goSPL, 6 receivers | 1.001 | 0.964–1.155 | 1792 m | 722 m | 1000 | 13.8 s |
| uwsp (explicit) | 1.000 | 1.000–1.000 | 1668 m | 684 m | 1676 | 66 s |

- **Same law.** goSPL's implicit solve meets $S = (U/K)A^{-m}$ to 0.3 % in the median. The 10–90 % spread comes from small-area nodes, where goSPL's slope differs from the steepest-descent slope used to check it.
- **Higher divides.** goSPL's relief is ~10 % higher; the difference is on the divides and hillslope nodes, not the channels.
- **A fitted $k_s$ misleads.** A least-squares fit of goSPL's slope–area cloud gives θ = 0.39, $k_s$ = 40 because of flats and outliers; the per-node ratio is the robust measure.

**6b. Escarpment** (NM4 set-up; goSPL `bc="wwwf"`, snapshots every 1 Myr).

![NM6 maps](figures_nm/NM6_escarpment_maps.png)

| Code | 2 Myr | 5 Myr | 10 Myr | eroded (1e12 m³) | wall |
|---|---|---|---|---|---|
| goSPL | 8.1 km | 44.7 km | 97.2 km | 0.677 / 2.588 / 4.758 | 7.8 s |
| fastscapelib | 8.6 km | 44.9 km | 98.7 km | 0.678 / 2.589 / 4.805 | 0.3 s |
| uwsp (NM4) | 8.8 km | 46.3 km | 99.1 km | 0.660 / 2.564 / 4.815 | 311 s |

The three codes agree on the retreat to 2 % at 10 Myr and on the eroded volume to 1–3 %.

**6c. Deposition** (6a set-up with $G$).

| Run | median $K A^m S/U$, G = 0 / 1 (analytic 1 / 2) | relief / relief(G=0) | wall (G = 1) |
|---|---|---|---|
| goSPL | 1.003 / 1.985 (10–90 %: 1.90–2.35) | 1.65 | 36.5 s |
| uwsp | 1.000 / 2.000 | 2.13 | 131 s |

- **Same $(1+G)$ steepening.** Both reach the Yuan et al. (2019) law; goSPL is within 1 % in the median.
- **Lower relief gain in goSPL** (1.65 vs 2.13). The channels steepen by $1+G$ in both codes, so the difference is off the channels. goSPL caps the deposited fraction at 0.99 of the incoming flux and treats depressions with its own fill, which likely keeps its divides lower than uwsp's.
- **Cost.** With $G > 0$ goSPL runs its sediment and sea-level phases every step, which makes it 5× slower than with $G = 0$.

**goSPL cost.** 77 % of goSPL's run is flow, and 59 % is the priority-flood fill alone; its accumulation KSP is only 5 %. See `LEM_comparison.md` §3.

## Not reproduced here

| Code | What it shows | Why not run here | What uwsp has instead |
|---|---|---|---|
| Badlands | deltas, marine stratigraphy, flexure, waves, reefs | needs a PETSc/Docker build | none of these processes; water and sediment stop at sea level |
| goSPL (not covered by NM6) | global paleo-landscapes on plate reconstructions, marine deposition, flexure | needs plate-reconstruction inputs | uwsp on `SphericalManifold` / shell surfaces (Tutorial Ex10–Ex12), coupled spherical shell (Coupling Ex2) |

## Summary of the findings

1. **Identical routing.** uwsp's steepest-descent routing reproduces fastscapelib's node by node, and its implicit KSP accumulation is as fast as fastscapelib's traversal.
2. **Same physics.** Steady states (NM2, NM5, NM6), diffusion (NM3) and transient retreat (NM4, NM6) agree with fastscapelib, Landlab, goSPL and the analytic solutions.
3. **Missing features**, compared with FastScape/goSPL/Landlab:
   - routing across depressions inside each step;
   - an implicit incision step;
   - cheaper network rebuilds.

   These account for 100–1000× longer serial run times.
4. **uwsp's own ground:**
   - distributed meshes;
   - spherical surfaces;
   - in-memory coupling with underworld3 Stokes.

   See `LEM_comparison.md`.
