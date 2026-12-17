# Worked examples — Quagmire's WEx1–WEx7 on underworld3

UW3 versions of the notebooks in Quagmire's `jupyterbook/WorkedExamples` (dev branch). Each notebook keeps the
original's steps, parameters and figures; stripy, gdal, lavavu and Quagmire's own meshes are replaced by
`quagmire3` on underworld3 meshes, rasterio, pyvista and cartopy.

Run them from this folder: each notebook adds `../../src` to `sys.path` to find `quagmire3` (formerly `uwsp`), and reads its data from
`../../data/` (the `CouplingQuagmire/data` folder). They write their figures and outputs here.

**Requirements:** `rasterio`, `cartopy`, `pyvista`, `pyproj` (WEx4), `h5py` (WEx6), e.g.
`pixi add -e amr-dev rasterio cartopy pyvista pyproj h5py`. Cartopy downloads the Natural Earth layers the first
time it draws them.

| Notebook | Data | Content |
|---|---|---|
| WEx1-ETOPO1-workflow | `NZEtopo1.tif` | New Zealand: land + coastal points → mesh, rivers, patch + swamp fill, float32 GeoTIFF of the filled DEM and a check of it, HDF5/XDMF output |
| WEx1b-ETOPO1-highres-workflow | `AustraliaEtopo1.tif` | Australia from a jittered 1000 × 1000 point cloud: cubic sampling, RBF smoothing, km units, sea level −20 m, lakes, flow before/after filling, pyvista 3-D view |
| WEx2-ETOPO1-Tasmania | `TasmaniaETOPO1-quagmire.tif` | Tasmania: single-direction routing, land-area integrals, the 100 largest catchments by uphill propagation |
| WEx3-GADEM9H-Tasmania | `Tasmania.tif` | the 9″ GA DEM (~1.2 M land points): pit filling, writes `dem9s-Tassie-no_bath.tif` and `dem9s-tassie-quagmire.tif` |
| WEx4-GADEM9H-Tasmania-Catchments | `dem9s-tassie-quagmire.tif` | the same DEM in MGA zone 55 (metres): filling, catchments, black-and-white river map, 3-D catchment view |
| WEx4p-… | `dem9s-tassie-quagmire.tif` | on a regular projected grid: `uw.meshing.StructuredQuadBox` (quadrilaterals) |
| WEx4s-… | `dem9s-tassie-quagmire.tif` | on the sphere: `mesh_from_spherical_points` (a surface in 3-D) |
| WEx5-GlobalModels | `ETOPO1_Bed_g_geotiff.tif` (+ optional `GlobalRainfall.tif`, `GlobalRunoff.tif`) | a global continent/ocean mesh, ETOPO1, rainfall and runoff, continental pit filling, global rivers; saves `output_WEx5/` |
| WEx6-Preliminary-crop | `ETOPO1_Bed_g_geotiff.tif` | cuts Australia out of ETOPO1 → `data/ETOPO1_Bed_g_Australia.h5` |
| WEx6-spherical-mesh-of-Australia | `ETOPO1_Bed_g_Australia.h5` | a refined spherical mesh of Australia, each rank reading its own window of the DEM |
| WEx6-UsingStoredMeshes | `output_WEx5/` | reloads the WEx5 mesh and fields and maps the rivers again |
| WEx7-Diffusion | — | elliptical point mesh: exact vs projected derivatives, diffusion with `uw.systems.Diffusion`, a short erosion + deposition + diffusion run with HDF5 output |

Order: WEx3 writes the DEM WEx4 reads (a copy from Quagmire is already in `data/`), WEx5 before
WEx6-UsingStoredMeshes, WEx6-Preliminary-crop before WEx6-spherical-mesh-of-Australia.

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
- **Online data.** WEx1 and WEx5 read ETOPO1 from a THREDDS server, WEx3 the GA DEM from a WCS server, WEx5
  rainfall and runoff from TerraClimate, WEx6 meshes from Quagmire's cloud store. Here the data come from
  `data/` (the download code is kept, commented). Without the TerraClimate files WEx5 uses a zonal rainfall
  pattern instead.
- **Tasmania.tif.** In this copy of the GA DEM the sea is 0 m (not negative), so WEx3 treats `height <= 0` as
  sea; with `< 0` the whole box would be meshed.
- **Sea level.** Where Quagmire overwrote `mesh.bmask` with `height > sea level`, the notebooks pass
  `Quagmire(..., base_level=...)`, which is re-applied after every topography change.
- **Swamp fill.** `quagmire3` no longer lifts the sea to 0 when it fills pits (see the main README), which is what
  lets the WEx1b and WEx5 loops reach zero pits with a sea level below 0.
- **Remaining pits.** WEx1, WEx3 and WEx4 end with a few pits (8, ~50, ~15 at the test resolutions) after the
  loops of the original; flat patches of the integer-metre ETOPO data are the hard cases. Add iterations if you
  need none.
- **Largest catchments in parallel.** Ranking the outflow points with `np.argsort` only orders each rank's
  own points; `quagmire3.global_descending` ranks them over the whole mesh, so the labels 0–99 are the same in
  serial and on any number of ranks.
- **Second QuagMesh.** WEx4 switches the same `Quagmire` to one downhill neighbour (`sp.downhill_neighbours = 1`)
  for the catchments instead of building a second mesh object.
- **Derivatives (WEx7).** Quagmire compared its `fn.math.grad` with stripy's spline gradients; here the L2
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
| WEx1b | `xres`, `yres` | 1000 (as Quagmire) | ~450 000 |
| WEx3, WEx4, WEx4s | `stride` | 1 (every DEM pixel, as Quagmire) | ~1.2–1.5 M |
| WEx4p | `stride` | 1 | 3.2 M (quadrilaterals) |
| WEx5 | `refinement` | 2 (Quagmire: 3) | ~230 000 (3 → ~0.9 M) |
| WEx6-spherical | `refinement` | 2 (Quagmire: 3) | ~240 000 (3 → ~1 M) |

All twelve notebooks were run as scripts in the session sandbox (2 cores, 7 GB) at reduced sizes
(`stride` 3–4, `xres = 300`, WEx5 `refinement_C = 5, refinement = 1`, ETOPO5 in place of ETOPO1, fewer time
steps in WEx7). Run times there: WEx1 87 s, WEx1b 20 s, WEx2 9 s, WEx3 94 s, WEx4 110 s,
WEx4p 212 s, WEx4s 58 s, WEx5 160 s, WEx6-UsingStoredMeshes 100 s, WEx6-Preliminary-crop 4 s,
WEx6-spherical 51 s, WEx7 188 s. WEx2 and WEx4s also ran on 2 ranks and gave the same catchments as in serial.
At full size use `mpiexec -n N` on the notebooks exported as scripts
(`jupyter nbconvert --to script`): everything except the plotting runs in parallel.
