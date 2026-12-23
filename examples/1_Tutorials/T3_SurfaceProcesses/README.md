# T3. Surface processes

Hillslope diffusion, stream-power erosion and deposition, a landscape-evolution loop, and physical units.
T3.1–T3.3 and T3.5 follow Quagmire's Tutorial Ex7, Ex7a, Ex8 and Ex9; T3.4 and T3.6 are new.

Run the notebooks from this folder: they add `../../../src` to `sys.path`. Data paths point to `../../data/`.

| Example | Typical figures |
|---|---|
| **[T3.1](T3.1-Linear-Diffusion.ipynb)**<br>Half-space cooling against the erfc solution; a 100× diffusive inclusion with flux arrows. | <img src="figures/T3.1_1.png" width="420"> <img src="figures/T3.1_2.png" width="420"> |
| **[T3.2](T3.2-NonLinear-Diffusion.ipynb)**<br>Slope-dependent creep clipping a steep ridge to the critical slope. | <img src="figures/T3.2_1.png" width="420"> <img src="figures/T3.2_2.png" width="420"> |
| **[T3.3](T3.3-Erosion-Deposition.ipynb)**<br>Stream power with local-equilibrium, saltation-length and ξ–q deposition. | <img src="figures/T3.3_1.png" width="420"> <img src="figures/T3.3_2.png" width="420"> |
| **[T3.4](T3.4-Erosion-Deposition-Precipitation.ipynb)**<br>Precipitation-dependent stream power (Husson et al. 2022; goSPL): rain shadow, $P^d$, deposition coefficient $G$. | <img src="figures/T3.4_1.png" width="420"> <img src="figures/T3.4_2.png" width="420"> |
| **[T3.5](T3.5-Landscape-Evolution.ipynb)**<br>Incision and hillslope creep in a time loop, with output. | <img src="figures/T3.5_1.png" width="420"> |
| **[T3.6](T3.6-Physical-Units.ipynb)**<br>A block uplifted at 1 mm/yr in physical units (km, mm/yr, kyr), run to steady state: $k_s$ within 0.3 % of U/K. | <img src="figures/T3.6_1.png" width="420"> |

**Note on time stepping (from N2).** `HillslopeDiffusion(theta=0.5)` is first order in time: underworld3's
`Diffusion` ignores `theta`, and `order=1` is backward Euler. Pass `order=2` (BDF2) for second order.
