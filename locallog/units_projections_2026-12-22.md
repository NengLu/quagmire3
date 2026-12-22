# Physical units and map projections (2026-12-22)

Following underworld3's development branch: its units system (`uw.units`, `uw.quantity`,
`model.set_reference_quantities`, unit-aware `mesh.X.coords`, `docs/examples/example_unit_aware_coordinates.py`,
tutorials 12-15) and the geographic-coordinates design (`docs/developer/design/GEOGRAPHIC_COORDINATE_SYSTEM_DESIGN.md`,
EPSG / pyproj for CRS). underworld3 has no CRS / EPSG support yet (design only), so projections are done in
quagmire3 with pyproj.

## New: `src/quagmire3/units.py`
- `to_model(value, expect=None)`: plain numbers / arrays / expressions pass through (model units); a quantity
  (`UWQuantity`, pint Quantity, `UnitAwareArray`) is converted with the model's reference quantities
  (`model.get_scale_for_dimensionality`), or to SI base units if there are none. `expect` refuses a quantity of
  another dimension (robust to 1 vs 1.0 exponents).
- `to_physical(values, units)`, `model_scale(units)`, `has_units(value)`.
- `erodibility_units(m, d)`: units of K in E = K P^d (PA)^m S^n, m^(1-d-3m) yr^(m+d-1).

## Quantities accepted at the boundary (converted once; the numerics are unchanged)
- `Quagmire`: `base_level`, `flat_tolerance`, every field through `_graph_values` (so `set_topography`,
  `set_outflow_mask`, precipitation, uplift), `breach_depressions(max_depth, max_length)`;
  `update_geometry` reads `mesh.X.coords` through `to_model` (with units it is a UnitAwareArray in metres).
- `ErosionDeposition`: `rainfall`, `efficiency` (checked against `erodibility_units(m, 0)`), `solve(timestep)`,
  `estimate_dt(units=None)` (a quantity when units are given).
- `ErosionDepositionPrecipitation`: `erodibility` (checked against `erodibility_units(m, d)`, also its setter),
  `uplift`, `solve(timestep)`.
- `HillslopeDiffusion`: `diffusivity`, `kappa_1` (m²/yr), `solve(timestep)`, `estimate_dt(units=None)`.
- Variables stay dimensionless (model units): underworld3's strict units refuse plain-array writes to a variable
  with units, and quagmire3 writes its variables directly.

## New: `src/quagmire3/mesh/geo.py` (needs pyproj; `geo` extra in pyproject)
- `transform` (exported as `transform_crs`), `utm_crs(lon, lat, datum)` (WGS 84 UTM via pyproj; GDA2020 MGA =
  EPSG:78zz, GDA94 MGA = EPSG:283zz), `equal_area_crs(lon0, lat0)` (LAEA PROJ string), `scale_factors(x, y, crs)`,
  `sample_lonlat_grid`, `sample_raster` (rasterio; points transformed to the raster's CRS), `node_coordinates(sp,
  units)`, `node_lonlat(sp, crs)`, `stream_segments(sp, threshold)`, `write_streams_geojson(path, sp, threshold,
  crs, to_crs="EPSG:4326")` (collective; rank 0 writes).

## Tests: `tests/test_units_geo.py` (7 tests; serial 7 passed, 2 ranks 6 + 1 skipped)
- conversions and dimension checks; erodibility units give a rate for several (m, d);
- the same run in physical units with 10 km and 1 km reference lengths (subprocesses): heights equal to 1e-8 m;
- UTM / MGA zones, transform round trip, UTM and equal-area scale factors, exact bilinear sampling of a linear
  field, node longitudes and latitudes, GeoJSON output.
- Whole suite (without test_coupling and the underworld3.coupling.lem import check): 144 passed.

## Tutorials (executed)
- `examples/Tutorial/Ex14-Physical-Units.ipynb`: reference 10 km / 1 Myr; 20 x 10 km block in km; uplift 1 mm/yr
  (0 on the outflow sides), K = 5e-5 m^-0.5 yr^-0.5, P = 1 m/yr, kappa = 0.01 m²/yr; 1253 steps to 2 Myr (~2 min).
  Channel steepness median 20.05 against (U/K) = 20.00 (m³/yr)^0.5; erosion 0.93 mm/yr mean.
- `examples/Tutorial/Ex15-Map-Projections.ipynb`: a 600 m cone near Meroo on a 0.001° EPSG:4326 grid; mesh in degrees
  vs mesh in EPSG:7856: steepest descent turned by up to 11.4° (theory tan θ' = cos²φ tan θ, 11.6°) vs 0.02°;
  box area +0.065 % in MGA, exact in LAEA; streams written as GeoJSON in EPSG:4326 and 7856 (output_Ex15/);
  the same calls on a mesh with units.

## Notes
- underworld3 locks a model's reference quantities once it has meshes: a new set needs `uw.reset_default_model()`.
- Outflow nodes are uplifted like any other node by `ErosionDepositionPrecipitation`; hold base level by passing
  the uplift times `sp.mask` (Ex14).
- Tested against the cloud copy of underworld3 (feature/surface-coupling with the units system), not the
  development branch build itself.
