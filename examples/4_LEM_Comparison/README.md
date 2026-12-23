# 4. Comparison with other landscape evolution models (C1–C7, formerly NM1–NM7)

**What this folder does.** It reproduces standard experiments from FastScape, goSPL and Landlab with quagmire3, and runs the reference codes side by side where they can be installed:

- **fastscapelib 0.3** (the C++/Python FastScape library);
- **Landlab 2.11**;
- **goSPL 2026.7** (Salles et al. 2020; global PETSc LEM).

Run times: re-run on 2026-12-23 (2 cores, two scripts at a time); the figures were regenerated then.

```bash
pip install fastscapelib landlab gospl ruamel.yaml   # into the uw3 environment (goSPL needs ruamel.yaml)
cd examples/4_LEM_Comparison
python C1-FlowRouting-vs-Fastscapelib.py   # ~1.5 min
python C2-UpliftErosion-SteadyState.py     # ~4 min (quagmire3 explicit run to 20 Myr)
python C3-HillslopeDiffusion-Uplift.py     # ~4 min
python C4-EscarpmentRetreat.py             # ~1 min
python C5-ErosionDeposition-G.py           # ~5 min
python C6-goSPL.py                         # ~3.5 min (goSPL inputs/outputs in C6_work/)
python C7-goSPL-Sphere.py                  # ~2 min (sphere; goSPL files in C7_work/)
```

- **Serial only.** The reference codes run on one process, and the comparisons map nodes one to one.
- **Outputs.** Figures go to `figures/`.
- **Helpers.** `nm_utils.py` builds quagmire3 and fastscapelib (`TriMesh`) on the same triangles, maps raster nodes, and fills pits.
- **Methods comparison.** `LEM_comparison.md` compares quagmire3 with Badlands, goSPL, FastScape and Landlab, function by function and method by method.

| Case | Reproduces | Codes | Reference |
|---|---|---|---|
| C1 | flow routing and accumulation | quagmire3, fastscapelib (same triangles) | each other; analytic cone (B1) |
| C2 | uplift vs stream power to steady state (Braun & Willett 2013, the FastScape demo) | quagmire3, fastscapelib raster D8, fastscapelib on the quagmire3 mesh | slope–area law $S=(U/K)A^{-m}$ |
| C3 | uplift + linear hillslope diffusion | quagmire3 FE, fastscapelib ADI | analytic double sine series |
| C4 | escarpment retreat (passive margin) | quagmire3, fastscapelib on the same mesh | each other |
| C5 | erosion–deposition with $G$ (Yuan et al. 2019; Davy & Lague 2009) | quagmire3, Landlab `ErosionDeposition` | $S=(1+G)(U/K)A^{-m}$ |
| C6 | goSPL side by side: steady state, escarpment, deposition $G$ | quagmire3, goSPL (same triangles), fastscapelib | slope–area law; each other; $(1+G)$ |
| C7 | goSPL on a sphere: two uplifted continents to steady state | quagmire3, goSPL (same spherical triangles) | slope–area law; water balance; each other |

## C1 — flow routing on identical triangles

![C1](figures/C1_routing.png)

**Receivers.** With single-flow routing the steepest-descent receivers of quagmire3 (`neighbour_rule="slope"`) and fastscapelib (`SingleFlowRouter`) are identical at every interior node of a cone and a rough cone. On the sombrero a few near-ties differ, by at most 3 upstream nodes.

**Drainage areas.** They differ only by each code's own node area (median < 1 %).

**Accuracy against the analytic cone** (KS distance, dx = 0.0125):

| Routing | KS distance |
|---|---|
| SFD, both codes | 0.019 |
| quagmire3, 3 receivers | 0.010 |
| fastscapelib MFD, $S^{0.5}$ | 0.013 |
| fastscapelib MFD, $S^1$ | 0.012 |

**Cost per call:**

| nodes | quagmire3 rebuild | quagmire3 accumulation (KSP) | fastscapelib route + accumulate |
|---|---|---|---|
| 8,012 | 2.5 ms (26 ms before 2026-11-29) | 1.0 ms | 0.70 ms |
| 126,294 | 42 ms (426 ms before) | 16 ms | 23 ms |

The rebuild got 10× cheaper on 2026-11-29 (`docs/Flow_solver_KSP_vs_cascade.md` §3.4–3.5, `examples/6_Performance/P2`).

## C2 — uplift and erosion to steady state

![C2](figures/C2_steady_state.png)

**Setup.** A 100 km square, U = 1 mm/yr, K = 2e-5, m = 0.4, n = 1, 101 × 101 nodes, 20 Myr.

| Run | $k_s$ (exact 50.0) | θ (exact 0.4) | max h | mean h | steps | wall time |
|---|---|---|---|---|---|---|
| fastscapelib, raster D8, implicit 20 kyr | 50.0 | 0.400 | 1923 m | 734 m | 1000 | 1.5 s |
| fastscapelib, quagmire3 triangles, implicit | 50.1 | 0.400 | 1898 m | 732 m | 1000 | 1.8 s |
| quagmire3, explicit (½ estimate_dt) | 49.8 | 0.400 | 1945 m | 740 m | 3902 | 158 s (1300 s before the faster rebuild) |

- **Same steady state.** All three runs reach the analytic one, with the same hypsometry and relief within 2.5 %.
- **Different cost.** quagmire3's explicit, CFL-limited steps and network rebuilds cost about 100× the wall time of fastscapelib's implicit O(n) kernel (1000× before the faster rebuild of 2026-11-29).

## C3 — uplift with linear hillslope diffusion

![C3](figures/C3_diffusion_uplift.png)

Maximum error relative to the steady maximum height, Δt = τ/100:

| nodes per side | fastscapelib ADI, t = τ/2 | fastscapelib ADI, t = 3τ | quagmire3 FE, t = τ/2 | quagmire3 FE, t = 3τ |
|---|---|---|---|---|
| 26 | 3.8e-3 | 4.6e-3 | 4.7e-3 | 6.3e-3 |
| 51 | 3.4e-3 | 3.6e-3 | 1.8e-3 | 2.2e-3 |
| 101 | 3.4e-3 | 3.5e-3 | 1.4e-3 | 1.2e-3 |

- **fastscapelib:** its error comes from the time step. It falls to 1.0e-3 with Δt = τ/400 and to 3.8e-4 with τ/1600.
- **quagmire3:** its error converges with dx.
- **Cost:** for 101² nodes and 300 steps, 0.1 s against 126 s (160 s before the faster rebuild; the FE solve is now most of it).

## C4 — escarpment retreat

![C4 maps](figures/C4_escarpment_maps.png)
![C4](figures/C4_escarpment_retreat.png)

**Setup.**

- A 1000 m plateau, 100 × 50 km, with a coast at x = 0.
- Stream power with K = 5e-6, m = 0.4, n = 1, no uplift.
- Both codes on the same triangles, starting from the same swamp-filled surface.

| | 2 Myr | 5 Myr | 10 Myr | steps | wall time |
|---|---|---|---|---|---|
| escarpment, fastscapelib Δt = 20 kyr | 8.6 km | 44.9 km | 98.7 km | 500 | 0.5 s |
| escarpment, fastscapelib Δt = 2 kyr | 8.7 km | 44.9 km | 98.3 km | 5000 | 5.1 s |
| escarpment, quagmire3 | 8.8 km | 46.3 km | 99.1 km | 394 | 35 s (311 s before the faster rebuild) |
| eroded volume (1e12 m³), fastscapelib 2 kyr / quagmire3 | 0.690 / 0.660 | 2.615 / 2.564 | 4.815 / 4.815 | | |

**Lesson: fill the pits.** Without filling the plateau's 1 m noise pits, quagmire3 retreated only half as far at 2 Myr. fastscapelib routes across depressions inside every step (`MSTSinkResolver`); quagmire3's erosion models do not. Here pits are swamp-filled after each quagmire3 step.

## C5 — erosion–deposition with G (FastScape/goSPL) vs v_s (Landlab)

![C5](figures/C5_erosion_deposition.png)

| Code | G (= v_s) | median $\lvert K A^m S/((1+G)U) - 1\rvert$ | max h / max h(G=0) | time to steady | wall time |
|---|---|---|---|---|---|
| quagmire3 | 0 / 1 / 3 | 2e-15 / 2e-7 / 2e-6 | 1 / 2.04 / 4.23 | 5.1 / 8.9 / 17.1 Myr | 22–86 s (180–470 s before) |
| Landlab | 0 / 1 / 3 | 1e-6 / 6e-6 / 5e-6 | 1 / 2.20 / 4.06 | 3.2 / 6.4 / 15.0 Myr | 21 s |

- **Same law.** Both satisfy the steady state of Yuan et al. (2019) node by node, which confirms that FastScape/goSPL's $G$ and Landlab's $v_s$ are the same parameter for unit runoff.
- **Fit scatter.** Landlab's D8 slope–area cloud has a few large-area nodes below the law (diagonal slopes), which biases a least-squares fit of $k_s$, θ.

## C6 — goSPL on the quagmire3 triangles

goSPL reads the quagmire3 mesh (`sp.coords`, `sp.simplices`) from an `.npz`, so all three codes work on the same nodes. goSPL is driven by a YAML file (`C6_work/<case>.yml`): implicit SPL, FGMRES flow KSP, priority-flood depressions, and boundary edges set by `bc` (`f` fixed, `w` wall).

![C6](figures/C6_gospl.png)

**6a. Steady state** (51², 100 km, $U$ = 1 mm/yr, $K$ = 2e-5, $m$ = 0.4, 20 Myr). The law is checked node by node with the steepest slope and single-flow area on the quagmire3 mesh.

| Run | median $K A^m S/U$ | 10–90 % | max h | mean h | steps | wall |
|---|---|---|---|---|---|---|
| goSPL, 1 receiver | 1.003 | 0.993–1.055 | 1839 m | 731 m | 1000 | 7.1 s |
| goSPL, 6 receivers | 1.001 | 0.964–1.155 | 1792 m | 722 m | 1000 | 13.8 s |
| quagmire3 (explicit) | 1.000 | 1.000–1.000 | 1668 m | 684 m | 1676 | 15 s (66 s before) |

- **Same law.** goSPL's implicit solve meets $S = (U/K)A^{-m}$ to 0.3 % in the median. The 10–90 % spread comes from small-area nodes, where goSPL's slope differs from the steepest-descent slope used to check it.
- **Higher divides.** goSPL's relief is ~10 % higher; the difference is on the divides and hillslope nodes, not the channels.
- **A fitted $k_s$ misleads.** A least-squares fit of goSPL's slope–area cloud gives θ = 0.39, $k_s$ = 40 because of flats and outliers; the per-node ratio is the robust measure.

**6b. Escarpment** (C4 set-up; goSPL `bc="wwwf"`, snapshots every 1 Myr).

![C6 maps](figures/C6_escarpment_maps.png)

| Code | 2 Myr | 5 Myr | 10 Myr | eroded (1e12 m³) | wall |
|---|---|---|---|---|---|
| goSPL | 8.1 km | 44.7 km | 97.2 km | 0.677 / 2.588 / 4.758 | 7.8 s |
| fastscapelib | 8.6 km | 44.9 km | 98.7 km | 0.678 / 2.589 / 4.805 | 0.3 s |
| quagmire3 (C4) | 8.8 km | 46.3 km | 99.1 km | 0.660 / 2.564 / 4.815 | 35 s (311 s before) |

The three codes agree on the retreat to 2 % at 10 Myr and on the eroded volume to 1–3 %.

**6c. Deposition** (6a set-up with $G$).

| Run | median $K A^m S/U$, G = 0 / 1 (analytic 1 / 2) | relief / relief(G=0) | wall (G = 1) |
|---|---|---|---|
| goSPL | 1.003 / 1.985 (10–90 %: 1.90–2.35) | 1.65 | 36.5 s |
| quagmire3 | 1.000 / 2.000 | 2.13 | 31 s (131 s before) |

- **Same $(1+G)$ steepening.** Both reach the Yuan et al. (2019) law; goSPL is within 1 % in the median.
- **Lower relief gain in goSPL** (1.65 vs 2.13). The channels steepen by $1+G$ in both codes, so the difference is off the channels. goSPL caps the deposited fraction at 0.99 of the incoming flux and treats depressions with its own fill, which likely keeps its divides lower than quagmire3's.
- **Cost.** With $G > 0$ goSPL runs its sediment and sea-level phases every step, which makes it 5× slower than with $G = 0$.

**goSPL cost.** 77 % of goSPL's run is flow, and 59 % is the priority-flood fill alone; its accumulation KSP is only 5 %. See `LEM_comparison.md` §3.

## C7 — goSPL and quagmire3 on a sphere

goSPL's main use is global models, so C7 runs both codes on **the same spherical triangles**: `SphericalManifold(cellSize=0.035)`, 12,339 nodes, ~220 km spacing. goSPL reads them with the coordinates multiplied by the Earth radius; the mesh is closed, so goSPL runs in global mode with no domain edges and sea level is the only base level.

- **Set-up.** Two continents, spherical caps of 35° and 22°, start 1–2 m above sea level; the ocean floor is at −1 m. Uplift 1 mm/yr on land; uniform rain 1 m/yr; $E = K A^m S$, $K = 5\times10^{-6}$, $m = 0.5$, $n = 1$; no deposition, diffusion or marine sedimentation (goSPL `nodep: True`, `seadepo: False`); 10 Myr.
- **quagmire3** runs on the unit sphere with heights and uplift divided by $R$. With $m = 0.5$ this leaves $K$ and the time unchanged. It uses `base_level=0`, single-flow routing, and land-only pit filling.
- **A goSPL bug** stops global runs with more than one landmass (`_fillFromEdges` sizes its pit-label array from the target column only, so the IndexError comes from a second continent's label). The script patches that one line at run time and prints a note when it does.

![C7](figures/C7_gospl_sphere.png)

**Routing.** goSPL's discharge equals quagmire3's drainage area on the same surface to 0.02 % in the median (10–90 %: 0.997–1.003). In both codes all the water of each continent leaves at the coast (outflow / land area 1.000 in quagmire3; 0.9996 and 1.0005 in goSPL).

**Steady state** (reached after ~2 Myr in both):

| Run | inland channels: median $K A^m S/U$ (10–90 %) | river mouths | mean h, C1 / C2 | max h, C1 / C2 | steps | wall |
|---|---|---|---|---|---|---|
| goSPL, Δt = 20 kyr | 1.0002 (0.999–1.001) | 1.60 (1.53–2.07) | 454 / 399 m | 1107 / 983 m | 500 | 10 s |
| goSPL, Δt = 5 kyr | — | 1.16 | 7 m above quagmire3 on average | | 800 (4 Myr) | 17 s |
| quagmire3 (explicit) | 1.0000 | 1.000 | 432 / 378 m | 1083 / 946 m | 1279 | 32 s (229 s before) |

- **Inland the codes agree with the law** to 0.1 %.
- **River mouths are a goSPL time-step effect.** A mouth drains into an ocean node that is never uplifted. goSPL's step erodes before that step's uplift reaches the receiver, so at steady state the mouth's slope is steeper by $1 + c$, with $c = K A^m \Delta t / \Delta x$: 1.599 measured against 1.586 predicted. Inland the receiver is uplifted too and the factor cancels. With Δt = 5 kyr the factor falls to 1.16 (predicted 1.146).
- **The continents sit on their mouths.** goSPL's mouths are 18 m higher (52 vs 34 m), so its continents are ~22 m (5 %) higher on average; 7 m with Δt = 5 kyr.
- **Cost.** goSPL 21 ms per step; quagmire3 25 ms per explicit step, 3× longer in total (180 ms and 22× before the faster rebuild of 2026-11-29). goSPL's profile is as on the plane: flow 68 % (priority-flood fill 53 %), flow KSP 5 %, erosion 21 %.

## Not reproduced here

| Code | What it shows | Why not run here | What quagmire3 has instead |
|---|---|---|---|
| Badlands | deltas, marine stratigraphy, flexure, waves, reefs | needs a PETSc/Docker build | none of these processes; water and sediment stop at sea level |
| goSPL (not covered by C6–C7) | paleo-landscapes on plate reconstructions, marine deposition, flexure | needs plate-reconstruction inputs | quagmire3 on `SphericalManifold` / shell surfaces (Tutorial Ex10–Ex12), coupled spherical shell (Coupling Ex2) |

## Summary of the findings

1. **Identical routing.** quagmire3's steepest-descent routing reproduces fastscapelib's node by node, and its implicit KSP accumulation is as fast as fastscapelib's traversal.
2. **Same physics.** Steady states (C2, C5, C6, and on a sphere C7), diffusion (C3) and transient retreat (C4, C6) agree with fastscapelib, Landlab, goSPL and the analytic solutions.
3. **Missing features**, compared with FastScape/goSPL/Landlab:
   - routing across depressions inside each step;
   - an implicit incision step;
   - (cheaper network rebuilds: done on 2026-11-29, 4–10× faster runs; P2.)

   The first two account for 3–100× longer serial run times.
4. **quagmire3's own ground:**
   - distributed meshes;
   - spherical surfaces;
   - in-memory coupling with underworld3 Stokes.

   See `LEM_comparison.md`.
