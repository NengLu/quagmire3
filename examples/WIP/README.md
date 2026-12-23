# WIP: precipitation-driven erosion and the Australian monsoon

| Notebook | Content |
|---|---|
| `../1_Tutorials/T3_SurfaceProcesses/T3.4-Erosion-Deposition-Precipitation.ipynb` (moved; was `Ex8P`) | A companion to Tutorial *T3.3 Erosion and deposition*: the precipitation-dependent stream-power law of Husson et al. (2022, Eq. 1) and goSPL, on the dome of Ex8. Water flux $PA$ against drainage area, the $P^d$ factor, goSPL's deposition coefficient $G$ (Yuan et al. 2019) with its sediment budget, a monsoon wet season against the same rain spread over the year, and a short landscape-evolution run with uplift and soil creep. |
| `Australia-Monsoon-Landscapes.ipynb` | The same model on Australia (ETOPO1, Australian Albers projection, ~110 000 nodes) under four idealised climates: no monsoon, present-like monsoon spread over the year, present-like monsoon in a five-month wet season, 50 % stronger monsoon. Erosion and deposition rates, sediment delivered to each coast and to Lake Eyre, river water fluxes, and 100 kyr of landscape evolution in each climate (output in `output_monsoon/`). |
| `Australia-Monsoon-Landscapes_simple_rivers.ipynb` | The general-audience figure, with the model's rivers compared with observed ones: the CSIRO Murray–Darling Basin DEM (rivers derived by flow routing on the DEM, MDB only) or HydroRIVERS (whole continent). Model rivers on a real river, model rivers with none nearby, and rivers that appear only with a 50 % stronger monsoon. Put `MDB_DEM_25m.tif` and/or `HydroRIVERS_v10_au_shp.zip` in `data/`; needs `geopandas` + `pyogrio` for HydroRIVERS. |

Run them from this folder (they add `../../src` to `sys.path` for `quagmire3` and read `../data/`, i.e. `examples/data/`).
Figures are also saved as PNG files in `figures_monsoon*/`; `figures/` holds a few typical ones (below). The Australia notebook writes one HDF5 + XDMF set
per climate to `output_monsoon/`: topography, change of height `dz`, erosion and deposition rates, water flux,
precipitation, sediment flux and a `continent` mask (1 on land, including Lake Eyre). Values outside the
continent are set to `ocean_value` (NaN by default, so ParaView leaves the sea blank; set it to `0.0` for
readers that need finite numbers). The Australia
notebook needs `rasterio` and `pyproj`; it takes a few minutes at `stride = 5`.

## Gallery

| Example | Typical figures |
|---|---|
| **[Australia-Monsoon-Landscapes](Australia-Monsoon-Landscapes.ipynb)**<br>precipitation under four climates; sediment delivered to each coast | <img src="figures/AML_1.png" width="420"> <img src="figures/AML_2.png" width="420"> |
| **[…_simple](Australia-Monsoon-Landscapes_simple.ipynb)**<br>the general-audience figure | <img src="figures/AML_simple_1.png" width="420"> |
| **[…_simple_rivers2](Australia-Monsoon-Landscapes_simple_rivers2.ipynb)**<br>model rivers against observed ones | <img src="figures/AML_simple_rivers2_1.png" width="420"> <img src="figures/AML_simple_rivers2_2.png" width="420"> |

## The model: `quagmire3.ErosionDepositionPrecipitation`

$$
\frac{\partial z}{\partial t} = U + \kappa \nabla^2 z - \epsilon\, P^d\, (PA)^m\, |\nabla z|^n + \frac{G}{PA}\, Q_s
$$

- **Erosion.** Husson et al. (2022) Eq. 1, the same as goSPL's $E = (K P^d)(\bar P A)^m S^n$: $P$ is the local
  precipitation rate, $PA$ the water flux (the upstream integral of $P$). Husson et al. used
  $\epsilon = 4\times10^{-6}$, $m = 0.5$, $n = 1$, $d = 0.42$, $\kappa = 5\times10^{-3}$ m²/yr.
- **Deposition.** goSPL's `G` (default 0, erosion only as in Eq. 1). With $G > 0$, the model of Yuan et
  al. (2019): each node keeps the fraction $G A_i / (PA)_i$ of the sediment flux $Q_s$ that passes it. The
  flux is solved down the flow network, and the sediment budget closes: eroded = deposited + delivered to the
  outflow nodes (tested).
- **Uplift** $U$: `uplift=` (number, field or expression).
- **Soil creep** $\kappa \nabla^2 z$: `uw.systems.Diffusion` on `sp.topography`, stepped with
  `sp.diffuse(hillslope, dt)`.
- **Seasons.** This part is not in goSPL. `precipitation=[(P_wet, f), (P_dry, 1 - f)]` computes the rates for
  each season with that season's precipitation *rate* and averages them over the year. The law is not linear
  in $P$, so a monsoon's wet season changes the long-term erosion: by $f^{1-d-m}$ for rain scaled uniformly
  (tested).
- `precipitation` may also be a callable `P(t)` for a climate that changes with time (`model.time`).

```python
from quagmire3 import Quagmire, ErosionDepositionPrecipitation

ed = ErosionDepositionPrecipitation(sp, precipitation=[(P_wet, 5 / 12), (P_dry, 7 / 12)],
                                    m=0.5, n=1.0, d=0.42, erodibility=4.0e-6, G=1.0, uplift=0.0)
dt = ed.estimate_dt()
ed.solve(timestep=dt)            # mid-point step of U - E + D
sp.diffuse(hillslope, dt)        # soil creep on the eroded surface
```

## Important: `sp.diffuse` (a bug fix that affects earlier notebooks)

`uw.systems.Diffusion` keeps its own copy of the previous solution and starts each `solve` from that copy,
not from the current values of the field it solves for. If the topography is eroded between two diffusion
steps, the next `hillslope.solve` silently puts the old surface back. Every earlier landscape-evolution loop
of the form

```python
erosion step that changes sp.topography
with sp.deform_topography():
    hillslope.solve(timestep=dt)
```

therefore lost its erosion at every step. This covers Tutorial Ex9, Ex10, Ex11 and Ex12, `Ex3_uw3_SurfaceProcesses`,
WorkedExamples W7 and the scaling script. `sp.diffuse(hillslope, dt)` resets the solver's stored copy to the
current topography first; those notebooks now use it. It is a uw3 issue (marked `TODO(BUG)` in `quagmire3`).
`tests/test_precipitation.py::test_diffuse_keeps_external_changes` is the regression test.

## Caveats of the Australia case

- **Rainfall is idealised.** The precipitation fields are a simple climatology: an arid background, monsoon
  rain in the north, trade-wind rain on the east coast, winter westerlies in the south. They are not observed
  data; the notebook shows where to plug in gridded rainfall.
- **Absolute rates are indicative only.** The erodibility depends on the mesh scale: Husson et al.'s value was
  for a ~1 km model, and these meshes are ~9 km. The ratios between scenarios are more meaningful than the
  absolute rates.
- **Processes left out:** tectonic uplift, lithology, vegetation, sea-level change and marine deposition.
- **Lake Eyre** lies below sea level, so it acts as a sink; the other closed basins are filled.
