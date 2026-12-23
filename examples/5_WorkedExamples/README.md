# 5. Worked examples: Quagmire's W1–W7 on underworld3

UW3 versions of the notebooks in Quagmire's `jupyterbook/WorkedExamples` (dev branch). Each notebook keeps the
original's steps, parameters and figures; stripy, gdal, lavavu and Quagmire's own meshes are replaced by
`quagmire3` on underworld3 meshes, rasterio, pyvista and cartopy.

Run them from this folder: each notebook adds `../../src` to `sys.path` to find `quagmire3`, and reads its data
from `../data/` (`examples/data/`; see `../data/README.md`). Figures go to `figures/`, outputs to `output_W*/`.

**Requirements:** `rasterio`, `cartopy`, `pyvista`, `pyproj` (W4), `h5py` (W6), e.g.
`pixi add -e amr-dev rasterio cartopy pyvista pyproj h5py`. Cartopy downloads the Natural Earth layers the first
time it draws them.

| Notebook | Data | Content |
|---|---|---|
| W1-ETOPO1-workflow | `NZEtopo1.tif` | New Zealand: land + coastal points → mesh, rivers, patch + swamp fill, float32 GeoTIFF of the filled DEM and a check of it, HDF5/XDMF output |
| W1b-ETOPO1-highres-workflow | `AustraliaEtopo1.tif` | Australia from a jittered 1000 × 1000 point cloud: cubic sampling, RBF smoothing, km units, sea level −20 m, lakes, flow before/after filling, pyvista 3-D view |
| W2-ETOPO1-Tasmania | `TasmaniaETOPO1-quagmire.tif` | Tasmania: single-direction routing, land-area integrals, the 100 largest catchments by uphill propagation |
| W3-GADEM9H-Tasmania | `Tasmania.tif` | the 9″ GA DEM (~1.2 M land points): pit filling, writes `dem9s-Tassie-no_bath.tif` and `dem9s-tassie-quagmire.tif` |
| W4-GADEM9H-Tasmania-Catchments | `dem9s-tassie-quagmire.tif` | the same DEM in MGA zone 55 (metres): filling, catchments, black-and-white river map, 3-D catchment view |
| W4p-… | `dem9s-tassie-quagmire.tif` | on a regular projected grid: `uw.meshing.StructuredQuadBox` (quadrilaterals) |
| W4s-… | `dem9s-tassie-quagmire.tif` | on the sphere: `mesh_from_spherical_points` (a surface in 3-D) |
| W5-GlobalModels | `ETOPO1_Bed_g_geotiff.tif` (+ optional `GlobalRainfall.tif`, `GlobalRunoff.tif`) | a global continent/ocean mesh, ETOPO1, rainfall and runoff, continental pit filling, global rivers; saves `output_W5/` |
| W6-Preliminary-crop | `ETOPO1_Bed_g_geotiff.tif` | cuts Australia out of ETOPO1 → `data/ETOPO1_Bed_g_Australia.h5` |
| W6-spherical-mesh-of-Australia | `ETOPO1_Bed_g_Australia.h5` | a refined spherical mesh of Australia, each rank reading its own window of the DEM |
| W6-UsingStoredMeshes | `output_W5/` | reloads the W5 mesh and fields and maps the rivers again |
| W7-Diffusion | — | elliptical point mesh: exact vs projected derivatives, diffusion with `uw.systems.Diffusion`, a short erosion + deposition + diffusion run with HDF5 output |

Order: W3 writes the DEM W4 reads (a copy from Quagmire is already in `data/`), W5 before
W6-UsingStoredMeshes, W6-Preliminary-crop before W6-spherical-mesh-of-Australia.

W1b, W4p and W6-UsingStoredMeshes are saved without figures.

## Gallery

| Example | Typical figures |
|---|---|
| **[W1](W1-ETOPO1-workflow.ipynb)**<br>New Zealand: the DEM and the flow paths | <img src="figures/W1_1.png" width="380"> <img src="figures/W1-Flowpath-1.png" width="380"> |
| **[W2](W2-ETOPO1-Tasmania.ipynb)**<br>Tasmania: flow paths and the 15 largest catchments | <img src="figures/W2-Flowpath-3.png" width="380"> <img src="figures/W2-15Catchments.png" width="380"> |
| **[W3](W3-GADEM9H-Tasmania.ipynb)**<br>the 9″ DEM and its rivers | <img src="figures/W3_1.png" width="380"> <img src="figures/W3-Flowpath-1.png" width="380"> |
| **[W4](W4-GADEM9H-Tasmania-Catchments.ipynb)**<br>rivers on the projected mesh | <img src="figures/W4-Flowpath-1.png" width="380"> |
| **[W4s](W4s-GADEM9H-Tasmania-Catchments.ipynb)**<br>rivers on the sphere | <img src="figures/W4s-Flowpath-1.png" width="380"> <img src="figures/W4s_1.png" width="380"> |
| **[W5](W5-GlobalModels.ipynb)**<br>the global mesh: elevation and runoff-weighted rivers | <img src="figures/W5_1.png" width="380"> <img src="figures/W5_2.png" width="380"> |
| **[W6](W6-spherical-mesh-of-Australia.ipynb)**<br>Australia on a refined spherical mesh: drainage area, filled topography | <img src="figures/W6_1.png" width="380"> <img src="figures/W6_2.png" width="380"> |
| **[W7](W7-Diffusion.ipynb)**<br>elevation, slope and projected derivatives on the elliptical mesh | <img src="figures/W7_1.png" width="380"> <img src="figures/W7_2.png" width="380"> |

## What is different from the Quagmire notebooks

- **Meshes from points.** `quagmire3.mesh_from_points(x, y, bmask)` triangulates on rank 0 with
  `scipy.spatial.Delaunay`, labels the `bmask == False` points (and the edges between them) as the `Outflow`
  boundary, and builds an underworld3 mesh, distributed in parallel; `Quagmire` routes water out through
  `Outflow` by default. `mesh_from_spherical_points` does the same on the sphere: a regional set is
  triangulated through a stereographic projection (exactly the spherical Delaunay triangulation, without the
  large triangles stripy put over the rest of the sphere), a global set by its convex hull.
- **Node order.** The mesh does not keep the order of the input points, so data go onto it with
  `quagmire3.interpolate_points(points, values, sp.topography.coords_nd)` and come back to the raster with
  `quagmire3.to_points(sp, var, points)` (both by coordinates; `to_points` gathers across ranks).
- **Online data.** W1 and W5 read ETOPO1 from a THREDDS server, W3 the GA DEM from a WCS server, W5
  rainfall and runoff from TerraClimate, W6 meshes from Quagmire's cloud store. Here the data come from
  `data/` (the download code is kept, commented). Without the TerraClimate files W5 uses a zonal rainfall
  pattern instead.
- **Tasmania.tif.** In this copy of the GA DEM the sea is 0 m (not negative), so W3 treats `height <= 0` as
  sea; with `< 0` the whole box would be meshed.
- **Sea level.** Where Quagmire overwrote `mesh.bmask` with `height > sea level`, the notebooks pass
  `Quagmire(..., base_level=...)`, which is re-applied after every topography change.
- **Swamp fill.** `quagmire3` no longer lifts the sea to 0 when it fills pits (see the main README), which is what
  lets the W1b and W5 loops reach zero pits with a sea level below 0.
- **Remaining pits.** W1, W3 and W4 end with a few pits (8, ~50, ~15 at the test resolutions) after the
  loops of the original; flat patches of the integer-metre ETOPO data are the hard cases. Add iterations if you
  need none.
- **Largest catchments in parallel.** Ranking the outflow points with `np.argsort` only orders each rank's
  own points; `quagmire3.global_descending` ranks them over the whole mesh, so the labels 0–99 are the same in
  serial and on any number of ranks.
- **Second QuagMesh.** W4 switches the same `Quagmire` to one downhill neighbour (`sp.downhill_neighbours = 1`)
  for the catchments instead of building a second mesh object.
- **Derivatives (W7).** Quagmire compared its `fn.math.grad` with stripy's spline gradients; here the L2
  projection of the P1 derivative is compared with the exact derivative and with the P1 gradient. The
  explicit predictor–corrector diffusion becomes `uw.systems.Diffusion`, and the legacy erosion loop at the end
  of the notebook (which does not run in Quagmire) is rebuilt with `ErosionDeposition`.
- **3-D views** use pyvista (`pv.set_jupyter_backend("static")` draws pictures; use `"client"` or `"trame"`
  for interactive ones). Output goes through `write_timestep` (HDF5 + XDMF for ParaView); for surfaces in 3-D
  `quagmire3.write_surface_timestep` also fixes the XDMF cell type.

## Size and run time

The notebooks keep the original resolutions where that is practical. Parameters near the top of the
notebooks reduce them:

| Notebook | Parameter | Default | Nodes at the default |
|---|---|---|---|
| W1b | `xres`, `yres` | 1000 (as Quagmire) | ~450 000 |
| W3, W4, W4s | `stride` | 1 (every DEM pixel, as Quagmire) | ~1.2–1.5 M |
| W4p | `stride` | 1 | 3.2 M (quadrilaterals) |
| W5 | `refinement` | 2 (Quagmire: 3) | ~230 000 (3 → ~0.9 M) |
| W6-spherical | `refinement` | 2 (Quagmire: 3) | ~240 000 (3 → ~1 M) |

All twelve notebooks were run as scripts in the session sandbox (2 cores, 7 GB) at reduced sizes
(`stride` 3–4, `xres = 300`, W5 `refinement_C = 5, refinement = 1`, ETOPO5 in place of ETOPO1, fewer time
steps in W7). Run times there: W1 87 s, W1b 20 s, W2 9 s, W3 94 s, W4 110 s,
W4p 212 s, W4s 58 s, W5 160 s, W6-UsingStoredMeshes 100 s, W6-Preliminary-crop 4 s,
W6-spherical 51 s, W7 188 s. W2 and W4s also ran on 2 ranks and gave the same catchments as in serial.
At full size use `mpiexec -n N` on the notebooks exported as scripts
(`jupyter nbconvert --to script`): everything except the plotting runs in parallel.
