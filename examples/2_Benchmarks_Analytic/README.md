# 2. Analytic benchmarks: quagmire3 algorithms against closed-form answers

These benchmarks test the core algorithms of the uw3 port of Quagmire (`quagmire3`). Each compares the result with a closed-form answer:

- flow routing;
- filling closed depressions ("water fill");
- catchment delineation;
- the surface-process updates.

Each script is a plain Python file with `# %%` cells, with a notebook version (`.ipynb`) alongside. Figures go to `figures/`. Shared helpers are in `benchmark_utils.py`:

- lattices;
- surface construction;
- parallel-safe gathering;
- contour flux;
- convergence orders.

```bash
cd examples/2_Benchmarks_Analytic
python B1-FlowAccumulation.py             # ~2 min
python B1.2-DownhillNeighbours.py         # ~5 min
python B2-PitFilling.py                   # ~1 min
python B3-Catchments.py                   # ~2 min
python B4-SurfaceProcesses.py             # ~1.5 min (4d runs to steady state; 77 s on 2026-12-23)
python B5-SlopeChoices.py                 # ~5 min
mpiexec -n 2 python B2-PitFilling.py      # gathers are parallel-safe
```

On 2 ranks, B2 reproduces the serial swamp-fill table exactly. Patch fill differs slightly, because its smoothing cloud is cut at the partition seams.

## Gallery

| Example | Typical figures |
|---|---|
| **[B1](B1-FlowAccumulation.py)**<br>upstream area: plane, cone, bowl; convergence | <img src="figures/B1_cumulative_flux.png" width="420"> <img src="figures/B1_convergence.png" width="420"> |
| **[B1.2](B1.2-DownhillNeighbours.py)**<br>one, two or three receivers: sombrero, wedge catchments, landscape | <img src="figures/B1.2_sombrero_neighbours.png" width="420"> <img src="figures/B1.2_cone_wedges.png" width="420"> |
| **[B2](B2-PitFilling.py)**<br>analytic lakes; convergence | <img src="figures/B2_lakes.png" width="420"> <img src="figures/B2_convergence.png" width="420"> |
| **[B3](B3-Catchments.py)**<br>straight ridges and Voronoi divides | <img src="figures/B3_catchments.png" width="420"> <img src="figures/B3_convergence.png" width="420"> |
| **[B4](B4-SurfaceProcesses.py)**<br>slope, kinematic wave, slope–area law, Yuan deposition | <img src="figures/B4_surface_processes.png" width="420"> |
| **[B5](B5-SlopeChoices.py)**<br>nodal vs downstream slope; lowest vs steepest receivers | <img src="figures/B5_slope_choices.png" width="420"> |

The flow-solver and rebuild-cost studies (formerly B6, B7) are now `../6_Performance/P1`, `P2`; the
numerical benchmarks without closed-form answers are in `../3_Benchmarks_Numerical/`.

Meshes are hexagonal lattices, regular or jittered by half a cell. A Delaunay triangulation of a square grid has arbitrary diagonals (its points are cocircular) and nodal areas that vary by ±30 %. The hexagonal lattice has a unique triangulation and equal areas, so the errors measured are those of the algorithm, not of the mesh.

## B1 — flow routing and accumulation (`sp.upstream_area`)

Surfaces whose flow lines are known exactly (Quinn et al. 1991; Tarboton 1997):

| Surface | Analytic area per unit contour length |
|---|---|
| plane $h = 0.1x$ | $a = L - x$ |
| divergent cone $h = -r$ | $a = \rho/2$ |
| convergent bowl $h = r$ | $a = (1-\rho^2)/(2\rho)$ |

**Measures.**

- *Conservation at the sinks.* Boundary nodes still pass water on along the boundary, so totals must be checked where water stops.
- *KS distance.* The flux through a contour is placed where each flow edge crosses it. The KS distance is the largest gap between the cumulative flux along the contour and the analytic one.

| Result (dx = 0.025) | |
|---|---|
| conservation at sinks | 1e-16 – 5e-14, every case |
| KS distance, jittered meshes | 0.013 – 0.046 |
| KS distance, regular plane, 2 receivers | 0.095 – 0.127 (sideways drift) |
| order of convergence (KS) | plane 0.9; cone and bowl 0.3 – 0.5 |

## B1.2 — one, two or three downhill neighbours (SFD vs MFD)

`B1.2-DownhillNeighbours.py` compares `downhill_neighbours = 1, 2, 3` in three settings.

1. **Quagmire's crenulated sombrero** (Ex4), figure `B1.2_sombrero_neighbours.png`, in the style of the Quagmire documentation:
   - upstream area coloured by catchment;
   - the *fuzzy catchments* of five rim sectors.

   The fuzzy catchment $f_k$ is the share of each node's water that leaves through sector $k$, with $f = \mathbf{D}^T f$ away from the rim (`benchmark_utils.drainage_fraction`). With one receiver it is the ordinary catchment; with two or three it fans out across the divides. The area draining to each sector changes by only about 2 % between $N = 1$ and $N = 3$.

2. **The cone $h = 1 - r$**, figure `B1.2_cone_wedges.png`. Its exact catchments are wedges. Measure: the area misrouted ($\int |f_k - \chi_k|\,dA$), and the width of that misrouted band along the divides, in mesh cells.

   | jittered mesh, dx = 0.01 | misrouted / wedge area | band width |
   |---|---|---|
   | N = 1, steepest rule | 0.17 | 1.7 cells |
   | N = 1, lowest rule | 0.27 | 2.7 cells |
   | N = 2, 3 | 0.23 – 0.25 | 2.3 – 2.5 cells |

   - Convergence is slow for every $N$ (order 0.2–0.4): a path routed between irregular neighbours drifts like a random walk.
   - On concentric rings, the lowest-neighbour rule with one receiver makes the flow paths spiral. The wedges rotate and capture 24 % too little area.

3. **Landscape evolution after goSPL's SFD/MFD comparison**, figure `B1.2_landscape_neighbours.png`. The setup:
   - a 900 m dome with a corrugated piedmont, R = 100 km, nodes 1 km apart;
   - $E = K(PA)^{1/2}S$, with the downstream slope;
   - 100 kyr of erosion.

   The figure shows:
   - (a) the initial DEM and the final relief;
   - (b) flow accumulation at 20 and 50 kyr;
   - (c) cumulative erosion.

   The sediment budget closes to 1e-12 for every $N$: the eroded volume equals the sediment delivered to the sinks.

   | N | eroded volume | max erosion | mean erosion |
   |---|---|---|---|
   | 1 (SFD) | 1.36e12 m³ | 568 m | 42.6 m |
   | 2 | 1.42e12 m³ | 445 m | 44.5 m |
   | 3 (MFD) | 1.45e12 m³ | 547 m | 45.5 m |

   - SFD makes narrow, branching channels, with incision concentrated in them.
   - MFD spreads the discharge across the hillslopes. Fewer, wider valleys form, and the incision is less concentrated.
   - With the steepest-receiver bed slope (the default), MFD erodes 4–7 % more in total.
   - With the routing-weighted slope it eroded about 10 % less instead: that slope is biased low by 20–30 % (see B5).

## B2 — pit filling (`low_points_swamp_fill`, `low_points_local_patch_fill`)

| Lake | Analytic level | Area | Volume |
|---|---|---|---|
| A: Gaussian pit on a slope; spills over the saddle at $x = 0.3717$ | 0.032239 | 0.0571 | 5.29e-4 |
| B: breached crater; spills through the rim notch | 0.6 exactly | 0.4202 | 0.1468 |

The area and volume come from the analytic surface on a 4000² raster.

**Swamp fill at dx = 0.01.**

| Lake | Level error | Area error | Volume error | Convergence order |
|---|---|---|---|---|
| A | 7e-7 | 0.4 % | < 0.1 % | 2.5 – 4 |
| B | 5e-4 | 0.0 % | 0.1 % | 2 – 3 |

No pits are left in either case.

**Patch fill** only lifts each pit part of the way. It leaves the pit in place, with 80–100 % of the lake volume missing. It is not a lake fill.

## B3 — catchments (`sp.catchments()`)

| Case | Surface | Analytic divides |
|---|---|---|
| A | corrugated slope with 4 valleys | straight ridges; each catchment has area exactly $LW/4$ |
| B | $h = \min_k \lvert\mathbf{x} - \mathbf{p}_k\rvert$ with 7 outlets | the Voronoi cells of the outlets |

The measure is the **misclassified area**: the nodal area labelled with the wrong outlet, as a fraction of the total.

| dx = 0.01 | height rule | slope rule |
|---|---|---|
| A, misclassified | 1.4 % | 0.4 % |
| B, misclassified | 0.5 % | 0.17 % |
| order | ≈ 1 | 0.7 – 1 |

## B4 — surface processes

| Test | Analytic solution | Result |
|---|---|---|
| 4a: nodal slope `sp.slope` | $\lvert\nabla h\rvert = 2r$ on a paraboloid | first order (0.97), RMS error 3e-3 at dx = 0.01 |
| 4b: diffusion through `sp.diffuse`, backward Euler | sine mode decay | order 0.93 in dt |
| 4b: diffusion through `sp.diffuse`, BDF2 | sine mode decay | order 2.02 in dt; 2.2 in dx |
| 4c: uplift against stream power, $m = 0$ | kinematic wave $h = U\min(t, x/K)$ | nodal slope: unstable at dx = 0.01; downstream slope: stable, order 0.96 |
| 4d: steady state, $m = 1/2$ | slope–area law $KA^mS = U$ at every node | nodal slope: unstable within ~15 steps; downstream slope: satisfied to 1e-4 (the stopping tolerance) |
| 4e: Yuan et al. (2019) deposition | $D/E = G/(1+G)$ exactly | 1e-15, any mesh, rule or number of receivers |

## B5 — slope and receiver choices (nodal vs downstream slope; lowest vs steepest receivers)

`B5-SlopeChoices.py` compares the four combinations of `slope="nodal"|"downstream"` and `neighbour_rule="height"|"slope"`. Figure: `B5_slope_choices.png`.

| Test | Nodal `sp.slope` | Downstream, lowest receivers | Downstream, steepest receivers |
|---|---|---|---|
| 5a. mean bias of $S/\lvert\nabla h\rvert$: plane / cone / paraboloid, dx = 0.01 | 0 / 0 / 0, first-order convergent | −1.8 / −9.9 / −6.1 % | −1.7 / −4.3 / −4.2 % |
| 5b. kinematic wave, jittered, dx = 0.02, Courant number C = 0.1 – 1.5 | unstable at every C | stable for C ≤ 1 | stable for C ≤ 1; smallest error |
| 5c. steady state | unstable within 14 steps | law exact to 1e-4; relief 0.187 | law exact to 1e-4; relief 0.167 |

**5a.** The downstream slope is a directional slope along an edge, so it is biased low by a mesh-dependent cosine and does not converge to $\lvert\nabla h\rvert$.

- With three receivers, the routing-weighted mean of the receiver slopes is 20–29 % low.
- That is why `downstream_slope()` now uses the steepest receiver; the weighted mean is still available as `kind="weighted"`.

**5c.** At steady state the nodal slope in channels is about twice the bed slope, because the P1 gradient there is dominated by the valley walls.

Analysis: `docs/Slope_rules_analysis.md`.

## Findings and changes to quagmire3

1. **Routing rule (`neighbour_rule`, new).**
   - Quagmire sends water to the *lowest* neighbours. On an unstructured mesh, a farther, lower node can win over a closer, steeper one.
   - `neighbour_rule="slope"` picks the steepest neighbours instead (drop / distance). It improves the B1 contour flux and cuts the misclassified area in B3 by 2–3×.
   - **Now the default** (2026-11-16). Pass `"height"` to reproduce Quagmire.
2. **Two receivers bias the flow sideways.** On a regular lattice the second receiver is always the same diagonal, because ties are broken by a fixed key. Use 1 or 3 receivers when the direction of flow matters.
3. **Fill the pits before `catchments()`.** A narrow valley floor that runs between the nodes leaves discrete pits, and nodes that drain into them get no outlet label.
4. **Use swamp fill to fill lakes.** Swamp fill gives the exact spill level and converges at second order or better. Patch fill is a smoother, not a lake fill.
5. **Stream power with the nodal slope is unstable (`slope="downstream"`, new).**
   - `sp.slope` is a centred gradient: the P1 gradient averaged at the node. In the explicit update of `ErosionDepositionPrecipitation`, it amplifies short waves once $K A^m \Delta t$ approaches the node spacing. This happens even well inside the step from `estimate_dt()`.
   - `ErosionDepositionPrecipitation(..., slope="downstream")` uses `sp.downstream_slope()` instead: the drop to the steepest receiver over its distance (B5). This is the upwind slope of Braun & Willett (2013) and goSPL.
   - With it, 4c and 4d are stable, and the steady state satisfies the slope–area law node by node.
   - **Now the default** for `ErosionDeposition` and `ErosionDepositionPrecipitation` (2026-11-16). Pass `slope="nodal"` to reproduce Quagmire.
6. **`sp.diffuse` kept only first order in time (fixed).**
   - `sp.diffuse` re-initialised the solver history at every call, so that it would notice erosion between solves. For `uw.systems.Diffusion(order=2)` (BDF2), this set every stored level to the current field, and the scheme stalled: the error grew as dt shrank.
   - `sp.diffuse` now adds the change made since the last solve to every stored level. BDF2 converges at second order again, and the result is unchanged for `order=1`.
   - Also note: `order=1` is backward Euler whatever `theta` is.
