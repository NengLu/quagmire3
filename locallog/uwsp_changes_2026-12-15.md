# uwsp changes in `coupling/uwspcm/uwsp` (summary, 2026-12-15)

Compared with the uwsp of 2026-11-29 (`coupling/CouplingQuagmire/uwsp`, after the rebuild-performance work of B7).

## In one line

uwsp now relies on underworld3 for everything that is not specific to surface processes: the mesh topology (`MeshTopology`), meshes of scattered points, surface extraction and output, and the tectonics–surface coupling (`underworld3.coupling.surface`). The old uwsp names stay as deprecated aliases that forward to underworld3 and emit a `DeprecationWarning`.

## Files

| File | Status | Lines (old → new) |
|---|---|---|
| `__init__.py` | changed | 39 → 49 |
| `_topology.py` | mostly removed | 292 → 68 |
| `meshing.py` | rewritten as aliases | 475 → 135 |
| `surfaceprocessing.py` | changed (graph build) | 1527 → 1498 |
| `coupling/__init__.py` | rewritten as lazy aliases | → 30 |
| `coupling/_aliases.py` | **new** | 193 |
| `coupling/adapters.py`, `coupler.py`, `transfer.py` | **removed** (moved to underworld3) | – |
| `_flowpc.py`, `dem.py`, `erosion_deposition.py`, `erosion_deposition_precipitation.py`, `plotting.py` | unchanged | – |
| `../pyproject.toml`, `../.gitignore` | **new** (uwsp is now an installable package, `uwsp 0.1.0`) | – |

## 1. Mesh topology from underworld3 (`surfaceprocessing.py`, `_topology.py`)

The flow-routing graph is now built on `underworld3.discretisation.MeshTopology(mesh, overlap=1)`, not on uwsp's own plex queries.

| Item | Before (uwsp) | Now (underworld3) |
|---|---|---|
| Overlapped graph DM | `mesh.dm.clone()` + `distributeOverlap(1)` + own P1 section | `MeshTopology(mesh, overlap=1).dm` |
| Owned / ghost nodes | leaves of the point SF | `MeshTopology.owned` |
| Node coordinates | read from the coordinate section | `MeshTopology.coords` |
| Cells, edges | `_topology.cell_vertex_table`, `edge_table` | `MeshTopology.cells`, `.edges` |
| Nodal (lumped) area | `_topology.nodal_area` + `_sync` | `MeshTopology.lumped_area` |
| Nodal slope (gradient) | `_topology.triangle_geometry` + `nodal_gradient` + `_sync` | `MeshTopology.gradient(h)` |
| Boundary (outflow) vertices | `_topology.boundary_vertices(dm, section, label_values)` | `MeshTopology.boundary_vertices(*names)` |
| Graph node → P1 variable row | k-d tree match of coordinates | `MeshTopology.mesh_vertex[owned]` (exact map, no search) |
| `sp.simplices` | `createSubDM` + cell table | `mesh.topology.cells` |

- **Outflow boundaries** are now selected by name: `outflow_boundaries` if given, else `"Outflow"` if the mesh has it, else `"All_Boundaries"` if present, else none (a closed surface such as a sphere, where `base_level` is used).
- **`_topology.py`** keeps only `natural_neighbour_table` (Quagmire's padded neighbour layout) and `ntriw`. Removed: `closure_points` / `section_offsets` / `fill_section` (and their pure-petsc4py fallbacks), `vertex_offsets`, `cell_vertex_table`, `edge_table`, `triangle_geometry`, `nodal_area`, `nodal_gradient`, `boundary_vertices`.
- **Import check:** `import uwsp` now raises `ImportError` if the underworld3 in use has no `discretisation.MeshTopology` (tested by feature, since development builds report version 0.0.0).

## 2. Meshing helpers are deprecated aliases (`meshing.py`)

| uwsp name (deprecated) | Now forwards to |
|---|---|
| `mesh_from_points(x, y, bmask)` | `uw.meshing.DelaunayMesh(x, y, on_boundary=~bmask, boundary_name="Outflow")` |
| `mesh_from_spherical_points(lons, lats, bmask)` | `uw.meshing.SphericalDelaunayMesh(..., on_boundary=~bmask, boundary_name="Outflow")` |
| `icosahedral_points` | `uw.meshing.icosahedral_points` |
| `extract_surface(mesh, b)` | `mesh.extract_surface(b)` (underworld3 now keeps the gmsh-seam faces) |
| `write_surface_timestep` | `mesh.write_timestep` |
| `fix_manifold_xdmf` | no-op, returns `False` (underworld3 writes the right cell type) |
| `load_surface_mesh(filename, outflow)` | `uw.discretisation.Mesh(filename)` (keeps the 3rd coordinate and labels; `outflow` ignored with a warning) |
| `read_surface_field(variable, filename)` | `variable.read_timestep(...)` (file name parsed into name / field / index) |

`bmask` keeps Quagmire's meaning (True on interior points); it is negated into underworld3's `on_boundary`. `lonlat_to_xyz` and `interpolate_points` stay in uwsp and are not deprecated. Four upstream-bug workarounds (seam hole, XDMF cell type, `Mesh(h5)` losing the 3rd coordinate, `read_timestep` on manifolds) are gone because underworld3 now handles them.

## 3. Coupling moved to underworld3 (`coupling/`)

`uwsp.coupling` no longer contains the coupler; it forwards to `underworld3.coupling.surface`. Names are resolved lazily (module `__getattr__`), so `import uwsp` still works with an underworld3 that has no surface coupling; using a name then raises `ImportError`.

| Old name (`uwsp.coupling`) | Now |
|---|---|
| `TectonicSurfaceCoupler(feedback="sticky_air" \| "ale")` | `SurfaceCoupler` with a `StickyAir(swarm, material, air_index, sediment_index)` or `ALE(bottom)` strategy |
| `TectonicSurfaceCoupler.update_surface_field(var)` | the `LevelSet(var)` strategy, attached once per variable |
| `UwspSurface(sp, ..., diffusivity=...)` | `backends.uwsp.UwspSurface(sp, ..., kappa=...)`; `base_level` must be on the `Quagmire`; sphere `radius` estimated from the nodes if not given; `move(rebuild=False)` no longer skips anything |
| `GoSPLSurface` | `backends.gospl.GosplSurface` |
| `BadlandsSurface` | not supported yet (raises `NotImplementedError`) |
| `SurfaceInterpolator(sp, points, geometry)` | `transfer.SurfaceInterpolator` over a `SurfaceLocator` |
| `unit_vectors` | `transfer.unit_vectors` |
| `available_surface_models()` | `available_backends()` (keys remapped to the old names) |
| `SurfaceModel` | `underworld3.coupling.surface.SurfaceModel` |

## Unchanged

The flow-routing and rebuild code of 2026-11-29 is kept as it was: receivers by `argmax`, CSR assembly of the downhill matrix, the topological block solve (`_flowpc.py`, `flow_pc="auto"`), fields filled on access (`upstream_area`, `slope`, `refresh_fields()`), the KSP / cascade solvers, pit filling, smoothing, and both erosion models.

## Points to check

- `self.area = self._graph.lumped_area` and the slope from `self._graph.gradient(h)` are no longer passed through `_sync`. That is right if `MeshTopology` already returns ghost-complete values; worth confirming with the tests on 2–4 ranks (`mpiexec -n 2 pytest tests/`).
- `uwsp/.ipynb_checkpoints/` holds old copies of `_topology.py`, `erosion_deposition.py` and `surfaceprocessing.py`. They are not imported, but they could be deleted or added to `.gitignore`.
- Examples, tests and docs that call the deprecated names (`mesh_from_points`, `extract_surface`, `uwsp.coupling.TectonicSurfaceCoupler`, `UwspSurface(diffusivity=...)`, ...) still work but now warn; they can be moved to the underworld3 names.
