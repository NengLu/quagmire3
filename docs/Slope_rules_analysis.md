# Slope-based rules in quagmire3: analysis of the benchmarks

*CouplingQuagmire / quagmire3, 2026-11-16. Evidence: `examples/2_Benchmarks_Analytic/` B1, B1.2, B3, B4 and B5. All numbers come from those scripts.*

## The two choices

Every stream-power model in quagmire3 makes two independent discrete choices.

| Choice | Original Quagmire | Slope-type rule (quagmire3 default since 2026-11-16) |
|---|---|---|
| Receivers of each node | `neighbour_rule="height"`: the $N$ **lowest** neighbours | `neighbour_rule="slope"`: the $N$ **steepest** neighbours, by drop / edge length |
| Slope $S$ in $E = K Q^m S^n$ | `slope="nodal"`: `sp.slope`, the P1 gradient averaged over the cells around the node (centred) | `slope="downstream"`: `sp.downstream_slope()`, the drop to the steepest receiver / edge length (upwind) |

They are separate: the receivers decide *where the water goes*; the slope decides *how hard it erodes*. To reproduce the original Quagmire, pass `neighbour_rule="height"` to `Quagmire` and `slope="nodal"` to `ErosionDeposition` / `ErosionDepositionPrecipitation`.

## 1. Receivers: steepest rather than lowest

On a regular grid the lowest and the steepest neighbour are usually the same node. On an unstructured triangulation they are not. Edges differ in length, so a farther node can be lower without being in the steepest direction. The lowest-neighbour rule then picks long, oblique edges.

| Benchmark | Measure | Lowest (`"height"`) | Steepest (`"slope"`) |
|---|---|---|---|
| **B3** corrugated slope, dx = 0.01 | area assigned to the wrong catchment | 1.36 % | **0.43 %** |
| **B3** Voronoi catchments, dx = 0.01 | area assigned to the wrong catchment | 0.52 % | **0.17 %** |
| **B1.2** cone wedges, jittered, dx = 0.01, N = 1 | misrouted area / wedge area | 0.27 | **0.17** |
| **B1.2** cone wedges, concentric rings, dx = 0.02, N = 1 | area captured by the sectors | −24 % (flow paths spiral) | **−5 %** |
| **B1** regular cone / bowl, dx = 0.025, N = 1 | KS distance of the contour flux | 0.064 / 0.096 | **0.052 / 0.065** |
| **B1** jittered plane / cone, dx = 0.025, N = 1 | KS distance | 0.034 / 0.038 | **0.032 / 0.031** |
| **B5c** steady state, uplift vs stream power | relief; steps to reach steady state | 0.187; 1354 | 0.167; 1059 |
| **B5a** downstream slope vs $\lvert\nabla h\rvert$ (cone) | mean bias | −9.9 % | **−4.3 %** |

**Why.**

- **Catchments.** A divide is where neighbouring flow paths part. Oblique receivers make paths zig-zag, which moves divides by a cell or more. The steepest-neighbour rule cuts catchment misclassification by a factor of 3 (B3).
- **Systematic drift.** The lowest-neighbour rule has a systematic drift on meshes whose edges share a preferred direction. On concentric rings, the paths spiral and whole catchments rotate (B1.2: −24 % area).
- **Longer paths.** Zig-zag paths are longer, so steady-state landscapes build about 12 % more relief and take longer to equilibrate (B5c).

**Where it does not matter, or is mixed.**

- **Pit filling (B2)** does not depend on the routing.
- **Mass conservation** is exact for both rules (B1: 1e-16).
- **Jittered convergent bowl (B1, N = 1, dx = 0.025):** the lowest rule is slightly better (KS 0.033 vs 0.041).
- **Convergence.** Neither rule converges fast. Divide positions converge at about first order (B3). Contour fluxes and fuzzy catchments converge more slowly (order 0.3–0.5; B1, B1.2), because a path routed between irregular neighbours drifts like a random walk.

The steepest rule reduces the error constant; it does not change the order.

## 2. Slope: downstream (upwind) rather than nodal (centred)

| Benchmark | Measure | Nodal `sp.slope` | Downstream |
|---|---|---|---|
| **B5a** slope of plane / cone / paraboloid | mean bias of $S/\lvert\nabla h\rvert$ | **0 / 0 / 0** (first-order convergent) | −1.7 / −4.3 / −4.2 % (steepest rule; does not converge) |
| **B5b** kinematic wave, jittered, dx = 0.02, Courant number C = 0.1 – 1.0 | stable? | **unstable at every C** | stable up to C = 1 |
| **B5b** kinematic wave, C = 0.4, dx = 0.04 / 0.02 / 0.01 | mean error / $Ut$ | 7e-3 / unstable / unstable | 1.8e-2 / 9.7e-3 / 6.1e-3 (first order) |
| **B4c** kinematic wave, regular lattice, dx = 0.01 | | unstable | stable, order 0.96 |
| **B4d / B5c** steady state, $m = 1/2$ | slope–area law $K A^m S = U$ | unstable within ~15 steps | holds to 1e-4 at every node |
| **B5c** same steady surface | nodal slope / law, in channels | — | 2.0 – 2.2 (median) |

**Measuring $|\nabla h|$.** As an estimate of the gradient, the nodal slope is better: it is unbiased and converges at first order. The downstream slope is a directional slope along one edge, $|\nabla h|\cos\varphi$. It is low by the mean cosine of the angle between that edge and the gradient: 2–4 % with the steepest rule, up to 10 % with the lowest rule. The bias does not vanish with refinement. In practice it acts as a slightly smaller erodibility $K$. For diagnostics, maps of slope, and anything that needs the true gradient, `sp.slope` remains the right field.

**Driving stream-power erosion.** The downstream slope is better, for two reasons.

1. **Stability.** Stream power is a nonlinear advection of the topography upstream: a kinematic wave moving at $K A^m$. An explicit update needs an *upwind* difference for stability, as in Braun & Willett (2013) and goSPL. The nodal slope is a centred difference, which amplifies the shortest waves. In B5b it is unstable at every Courant number on a jittered mesh. It survives only short runs on coarse meshes, which is why the problem went unnoticed in Quagmire's examples. `estimate_dt()` does not protect it.
2. **Bed slope.** Stream-power laws are written for the *bed slope* of the channel. A channel node sits at the bottom of a V-shaped valley, and the gradient averaged over its cells is dominated by the valley walls. At steady state the nodal slope of a channel is about twice the bed slope that balances uplift (B5c). The downstream slope follows the water, so it measures the bed.

**Several receivers.** The first version of `downstream_slope` averaged the slopes to all $N$ receivers with the routing weights. With $N = 3$ that was 20–29 % low (B5a). The default is now the slope to the **steepest receiver**, `downstream_slope(kind="steepest")`, whose bias does not depend on $N$; the weighted mean is still available as `kind="weighted"`. The choice changes SFD/MFD comparisons:

- with the steepest receiver, MFD erodes 4–7 % more in total than SFD (B1.2);
- with the weighted slope it eroded 10 % less.

## 3. What changed in the code

- `Quagmire(..., neighbour_rule="slope")` is the default (was `"height"`).
- `ErosionDeposition(..., slope="downstream")` and `ErosionDepositionPrecipitation(..., slope="downstream")` are the defaults (were nodal). `estimate_dt()` uses the same slope as the erosion law.
- `Quagmire.downstream_slope(kind="steepest")`: the default is the steepest receiver; `kind="weighted"` keeps the routing-weighted mean.
- `ErosionDeposition.slope_values()` returns the slope the erosion law uses.
- The symbolic `stream_power_fn` still uses `sp.slope`, because it must be a mesh field.
- The original behaviour is kept as an option:

  ```python
  sp = Quagmire(mesh, downhill_neighbours=2, neighbour_rule="height")
  ed = ErosionDepositionPrecipitation(sp, ..., slope="nodal")
  ```

**Consequences for existing work.**

- Results of earlier notebooks will differ from their saved outputs:
  - tutorials T3.5 and T1.4–T1.6;
  - W7;
  - Australia-Monsoon-Landscapes;
  - the coupling examples.
- In the coupling the receivers move slightly, and erosion now uses the bed slope. Absolute erosion rates change by tens of percent where channels are incised.
- Calibrated erodibilities (for example Husson et al. 2022, ε = 4e-6) were obtained with gradient-type slopes on rasters. Re-check them before relying on absolute rates.
- The test suite was updated and passes: the by-hand erosion test covers both slopes, and one coupling budget tolerance is now relative to all the volumes moved.

## 4. Remaining limitations

- **Mesh dependence remains.** No local rule removes the drift of flow paths on unstructured meshes. Multiple receivers trade sharp but noisy divides for smooth but blurred ones (B1.2: a band 1–2.5 cells wide). Neither rule converges faster than order 0.3–0.5 for flux-weighted measures.
- **The downstream slope underestimates $|\nabla h|$** by a few percent and does not converge to it. A gradient-reconstructed upwind slope would remove that bias: for example the gradient on the upwind cell, or a D∞-type facet slope (Tarboton 1997). It is a possible next step.
- **Time stepping is still explicit.** The upwind slope makes the explicit step stable for $C \le 1$, not unconditionally. An implicit solve along the stack (Braun & Willett 2013) would remove the step limit for $n = 1$.
