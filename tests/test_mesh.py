"""2. Building the surface: meshes, outflow boundaries, spheres, writing and reloading, the mesh helpers.

* nodal areas sum to the area of the domain and equal ``ntriw``; the node graph is the cell edge set;
* the outflow boundary: ``All_Boundaries`` by default, ``outflow_boundaries=[...]``, or the
  ``"Outflow"`` points of a point-cloud mesh (``DelaunayMesh``);
* spheres: nodal areas equal the cell areas; a surface cut from a shell is closed;
  ``mesh_from_spherical_points`` puts its nodes on the sphere, its triangles' solid angles sum
  to :math:`4\\pi`, and its area is within the chord bound :math:`(1 - r^2/R^2)\\,4\\pi R^2`;
* a surface and its fields survive ``write_timestep`` and a reload, boundary labels included;
  ``write_surface_timestep`` / ``load_surface_mesh`` / ``read_surface_field`` return the
  analytic field written, node for node; ``fix_manifold_xdmf`` leaves a 3-D triangle XDMF as it is;
* a run restarted from ``write_output`` / ``ModelOutput`` (heights and model time) follows the
  run that never stopped;
* a surface that moves with the material (``mesh.deform`` + ``update_geometry``) is the surface
  built on the moved mesh;
* ``lonlat_to_xyz``, ``lonlat``, ``interpolate_points``, ``write_geotiff`` (an analytic field at
  its template's pixel centres), and the deprecated aliases of underworld3's mesh functions.
"""

import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import sympy
import underworld3 as uw

import quagmire3
from quagmire3 import Quagmire, ntriw, mesh_topology, ErosionDepositionPrecipitation, HillslopeDiffusion
from _helpers import gsum, gmax, shared_path, hex_points, point_surface, gather

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]


@pytest.fixture(scope="module")
def box():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(2.0, 1.0), cellSize=0.08)
    return Quagmire(mesh, downhill_neighbours=1)


# ------------------------------------------------------------------ meshes and the node graph

def test_nodal_area_sums_to_box_area(box):
    assert gsum(box.nodal_area.array[box._var_index, 0, 0]) == pytest.approx(2.0, rel=1.0e-12)


@pytest.mark.skipif(uw.mpi.size > 1, reason="ntriw sees only local cells; compared in serial")
def test_nodal_area_matches_ntriw(box):
    coords = np.asarray(box.topography.coords)
    area, _ = ntriw(coords[:, 0], coords[:, 1], box.simplices)
    assert np.allclose(area, box.nodal_area.array[:, 0, 0], rtol=1.0e-12, atol=0.0)


def test_node_graph_is_the_cell_edge_set(box):
    cells = box._cells
    edges = np.vstack([cells[:, [0, 1]], cells[:, [1, 2]], cells[:, [2, 0]]])
    expected = {tuple(sorted(e)) for e in edges}
    nn, count = box.natural_neighbours, box.natural_neighbours_count
    found = {tuple(sorted((i, j))) for i in range(box.npoints) for j in nn[i, 1:count[i]]}
    assert found == expected


def test_default_outflow_is_the_whole_boundary(box):
    xy = np.asarray(box.coords)[box._owned]
    on_edge = (np.abs(xy[:, 0]) < 1e-9) | (np.abs(xy[:, 0] - 2) < 1e-9) | (np.abs(xy[:, 1]) < 1e-9) \
        | (np.abs(xy[:, 1] - 1) < 1e-9)
    assert np.array_equal(~np.asarray(box.bmask)[box._owned], on_edge)
    # mask is 1 inside, 0 on the outflow nodes
    mask = np.asarray(box.mask.array[box._var_index, 0, 0])
    assert np.array_equal(mask == 0.0, on_edge)


def test_outflow_boundaries_can_be_chosen():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(2.0, 1.0), cellSize=0.1)
    sp = Quagmire(mesh, downhill_neighbours=1, outflow_boundaries=["Left"])
    outflow = np.asarray(sp.coords)[sp._owned][~np.asarray(sp.bmask)[sp._owned]]
    assert np.allclose(outflow[:, 0], 0.0)
    assert gsum(len(outflow)) > 0


def test_point_cloud_mesh_has_an_outflow_boundary():
    """DelaunayMesh: the flagged points become the "Outflow" boundary, which Quagmire uses by default."""
    rng = np.random.default_rng(0)
    pts = rng.uniform(-1.0, 1.0, size=(1500, 2))
    edge = np.linspace(-1.0, 1.0, 30)
    ring = np.vstack([np.c_[edge, -np.ones(30)], np.c_[edge, np.ones(30)],
                      np.c_[-np.ones(28), edge[1:-1]], np.c_[np.ones(28), edge[1:-1]]])
    xy = np.vstack((pts, ring))
    on_boundary = np.r_[np.zeros(len(pts), bool), np.ones(len(ring), bool)]
    sp = point_surface(xy[:, 0], xy[:, 1], on_boundary, lambda x, y: 2.0 - x**2 - y**2, downhill_neighbours=1)
    assert "Outflow" in [b.name for b in sp.mesh.boundaries]
    assert gsum((~np.asarray(sp.bmask))[sp._owned]) == len(ring)
    # a dome: all the area leaves through the outflow nodes
    total = gsum(sp.area[sp._owned])
    upstream = sp._graph_values(sp.upstream_area)
    assert total == pytest.approx(4.0, rel=1e-10)
    assert gsum(upstream[sp._outflow_points()]) == pytest.approx(total, rel=1e-8)


def test_quagmire_needs_a_surface_mesh():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0, 0.0), maxCoords=(1.0, 1.0, 1.0), cellSize=0.5)
    with pytest.raises(ValueError, match="dim=2"):
        Quagmire(mesh)


# ------------------------------------------------------------------ surfaces in 3-D

@pytest.fixture(scope="module")
def sphere():
    mesh = uw.meshing.SphericalManifold(radius=1.0, cellSize=0.15)
    return Quagmire(mesh, downhill_neighbours=2, base_level=0.0)


def test_sphere_nodal_area_matches_cell_areas(sphere):
    dm = sphere.mesh.dm
    c_start, c_end = dm.getHeightStratum(0)
    cell_area = sum(dm.computeCellGeometryFVM(c)[0] for c in range(c_start, c_end))
    total = gsum(sphere.nodal_area.array[sphere._var_index, 0, 0])
    assert total == pytest.approx(uw.mpi.comm.allreduce(cell_area), rel=1.0e-12)
    assert total == pytest.approx(4.0 * np.pi, rel=0.02)          # polyhedral approximation of the sphere


def test_surface_cut_from_a_shell_is_closed():
    shell = uw.meshing.SphericalShell(radiusOuter=1.0, radiusInner=0.55, cellSize=0.25)
    surface = shell.extract_surface("Upper")
    assert surface.dim == 2 and surface.cdim == 3
    sp = Quagmire(surface, downhill_neighbours=1)
    assert np.all(sp.bmask)                                         # no boundary: a closed sphere
    if uw.mpi.size == 1:
        counts = [np.diff(surface.dm.getDepthStratum(d))[0] for d in range(3)]
        assert counts[0] - counts[1] + counts[2] == 2                # Euler characteristic of a sphere


ICO_RADIUS = 2.0


@pytest.fixture(scope="module")
def ico_sphere():
    """The deprecated ``mesh_from_spherical_points`` on icosahedral points; those south of 60 S flow out."""
    lon, lat = quagmire3.lonlat(quagmire3.icosahedral_points(3))
    bmask = lat > -60.0
    with pytest.warns(DeprecationWarning, match="SphericalDelaunayMesh"):
        mesh = quagmire3.mesh_from_spherical_points(lon, lat, bmask=bmask, radius=ICO_RADIUS)
    return mesh, int(np.count_nonzero(~bmask))


def _outflow_count(mesh):
    top = mesh_topology(mesh)
    return int(gsum(top.owned[top.boundary_vertices("Outflow")]))


def test_mesh_from_spherical_points_tiles_the_sphere(ico_sphere):
    mesh, n_outflow = ico_sphere
    R = ICO_RADIUS
    top = mesh_topology(mesh)
    assert (mesh.dim, mesh.cdim) == (2, 3)
    assert gmax(np.abs(np.linalg.norm(top.coords, axis=1) / R - 1.0)) < 1.0e-14
    assert _outflow_count(mesh) == n_outflow

    a, b, c = (top.coords[top.cells[:, k]] / R for k in range(3))
    # solid angles of the triangles (Van Oosterom & Strackee 1983): they cover the sphere once
    # signed: an inward-facing cell would subtract its angle (the mesh orients every cell outward)
    triple = np.einsum("ij,ij->i", a, np.cross(b, c))
    assert gsum(triple <= 0.0) == 0
    omega = 2.0 * np.arctan2(triple,
                             1.0 + np.einsum("ij,ij->i", a, b) + np.einsum("ij,ij->i", b, c)
                             + np.einsum("ij,ij->i", c, a))
    assert gsum(omega) == pytest.approx(4.0 * np.pi, rel=1.0e-12)

    # A chord triangle of circumradius r lies sqrt(R^2 - r^2) from the centre, so it projects onto
    # at most R^2 / (R^2 - r^2) times its own area of the sphere; an inscribed convex polyhedron
    # has less area than its sphere.
    ab, bc, ca = (R * np.linalg.norm(p - q, axis=1) for p, q in ((a, b), (b, c), (c, a)))
    r = ab * bc * ca / (2.0 * R ** 2 * np.linalg.norm(np.cross(b - a, c - a), axis=1))
    ratio = gsum(top.lumped_area[top.owned]) / (4.0 * np.pi * R ** 2)
    assert 1.0 - (gmax(r) / R) ** 2 <= ratio < 1.0


# ------------------------------------------------------------------ a moving (Lagrangian) surface

def test_update_geometry_matches_a_surface_built_on_the_moved_mesh():
    """Values ride with their nodes (RemeshPolicy.CARRY); areas, distances and rivers follow."""
    from underworld3.discretisation.remesh import RemeshPolicy

    def warp(X):
        x, y = X[:, 0], X[:, 1]
        return np.column_stack([x + 0.08 * np.sin(np.pi * x) * np.sin(np.pi * y),
                                y + 0.4 * np.sin(np.pi * y) * x * (1 - x)])

    def height(X):
        return 1 + X[:, 1] + 0.3 * np.sin(7 * X[:, 0]) + 0.05 * np.cos(13 * X[:, 0] * X[:, 1])

    def surface():
        return Quagmire(uw.meshing.UnstructuredSimplexBox(minCoords=(0, 0), maxCoords=(1, 1),
                                                          cellSize=1 / 30, regular=False))

    moved = surface()
    moved.set_topography(height(np.asarray(moved.topography.coords)))
    h0 = np.array(moved.topography.array[:, 0, 0])
    for var in moved.mesh.vars.values():
        var.remesh_policy = RemeshPolicy.CARRY
    moved.mesh.deform(warp(np.asarray(moved.mesh.X.coords)))
    moved.update_geometry()
    assert np.array_equal(moved.topography.array[:, 0, 0], h0)        # carried, not re-interpolated

    built = surface()
    built.mesh.deform(warp(np.asarray(built.mesh.X.coords)))
    built = Quagmire(built.mesh)
    built.set_topography(h0)

    assert gsum(moved.nodal_area.array[moved._var_index, 0, 0]) == pytest.approx(1.0, rel=1e-12)
    assert np.allclose(moved.nodal_area.array, built.nodal_area.array, rtol=1e-12)
    assert moved.delta == pytest.approx(built.delta, rel=1e-12)
    assert np.allclose(moved.upstream_area.array, built.upstream_area.array, rtol=1e-10, atol=1e-14)
    assert np.allclose(moved.slope.array, built.slope.array, rtol=1e-10, atol=1e-14)


# ------------------------------------------------------------------ writing and reloading

def test_surface_survives_writing_and_reloading(tmp_path):
    out = shared_path(tmp_path)
    x, y = hex_points(1.0, 0.6, 0.05, jitter=0.4)
    sp = point_surface(x, y, x < 1e-9, lambda x, y: 0.1 * x + 0.02 * np.sin(7 * y), downhill_neighbours=1)
    sp.refresh_fields()
    sp.mesh.write_timestep("surface", 0, outputPath=out, meshVars=[sp.topography, sp.upstream_area])
    uw.mpi.barrier()                                                # rank 0 writes the XDMF file
    for name in ("surface.mesh.00000.h5", "surface.mesh.h.00000.h5", "surface.mesh.A_up.00000.h5",
                 "surface.mesh.00000.xdmf"):
        assert os.path.exists(os.path.join(out, name))

    mesh = uw.discretisation.Mesh(os.path.join(out, "surface.mesh.00000.h5"))
    assert "Outflow" in [b.name for b in mesh.boundaries]           # the outflow boundary is kept
    h = uw.discretisation.MeshVariable("h_back", mesh, 1, degree=1)
    h.read_timestep("surface", "h", 0, outputPath=out)
    sp2 = Quagmire(mesh, downhill_neighbours=1)
    sp2.set_topography(np.array(h.array[:, 0, 0]))

    c1, h1, a1 = gather(sp, sp.topography, sp.upstream_area)
    c2, h2, a2 = gather(sp2, sp2.topography, sp2.upstream_area)
    assert np.allclose(c1, c2) and np.allclose(h1, h2)
    assert np.allclose(a1, a2, rtol=1e-10)                          # the same network on the reloaded mesh


def test_sphere_field_survives_writing_and_reading(tmp_path):
    out = shared_path(tmp_path)
    mesh = uw.meshing.SphericalManifold(radius=1.0, cellSize=0.4)
    h = uw.discretisation.MeshVariable("h", mesh, 1, degree=1)
    h.array[:, 0, 0] = np.asarray(h.coords)[:, 2]
    mesh.write_timestep("sphere", 0, outputPath=out, meshVars=[h])
    loaded = uw.discretisation.Mesh(os.path.join(out, "sphere.mesh.00000.h5"))
    assert loaded.cdim == 3
    back = uw.discretisation.MeshVariable("h_back", loaded, 1, degree=1)
    back.read_timestep("sphere", "h", 0, outputPath=out)
    error = np.abs(np.asarray(back.array)[:, 0, 0] - np.asarray(back.coords)[:, 2])
    assert gmax(error) < 1.0e-12


def _ico_field(xyz):
    return np.sin(2.0 * xyz[:, 0]) + xyz[:, 1] * xyz[:, 2]


def test_deprecated_surface_io_returns_the_field_written(ico_sphere, tmp_path):
    """``write_surface_timestep``, ``load_surface_mesh`` and ``read_surface_field``."""
    out = shared_path(tmp_path)
    mesh, n_outflow = ico_sphere
    f = uw.discretisation.MeshVariable("f_io", mesh, 1, degree=1)
    f.array[:, 0, 0] = _ico_field(np.asarray(f.coords))
    with pytest.warns(DeprecationWarning, match="mesh.write_timestep"):
        quagmire3.write_surface_timestep(mesh, "ico", 3, outputPath=out, meshVars=[f])
    uw.mpi.barrier()                                                # rank 0 writes the XDMF file

    with pytest.warns(DeprecationWarning, match="discretisation.Mesh"), \
            pytest.warns(UserWarning, match="outflow is ignored"):
        loaded = quagmire3.load_surface_mesh(os.path.join(out, "ico.mesh.00000.h5"), outflow=[0])
    assert loaded.cdim == 3 and _outflow_count(loaded) == n_outflow
    back = uw.discretisation.MeshVariable("f_back", loaded, 1, degree=1)
    with pytest.warns(DeprecationWarning, match="read_timestep"):
        assert quagmire3.read_surface_field(back, os.path.join(out, "ico.mesh.f_io.00003.h5")) is back
    # the file holds float64 values and coordinates, so the field comes back bit for bit
    assert gmax(np.abs(np.asarray(back.array)[:, 0, 0] - _ico_field(np.asarray(back.coords)))) == 0.0

    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="not a write_timestep variable"):
        quagmire3.read_surface_field(back, os.path.join(out, "ico.mesh.00000.h5"))


def test_fix_manifold_xdmf_has_nothing_to_repair(ico_sphere, tmp_path):
    """underworld3 already writes a surface in 3-D as triangles on XYZ vertices; the file is left as it is."""
    import h5py

    out = shared_path(tmp_path)
    mesh, _ = ico_sphere
    mesh.write_timestep("ico", 0, outputPath=out, meshVars=[])
    uw.mpi.barrier()
    xdmf = os.path.join(out, "ico.mesh.00000.xdmf")
    with open(xdmf, "rb") as file:
        before = file.read()
    with pytest.warns(DeprecationWarning, match="write_timestep"):
        assert quagmire3.fix_manifold_xdmf(xdmf) is False
    with open(xdmf, "rb") as file:
        assert file.read() == before

    grid = ET.fromstring(before).find(".//Grid")
    topology, geometry = grid.find("Topology"), grid.find("Geometry")
    n_vertices = 10 * 4 ** 3 + 2                                    # the level-3 icosahedral points
    n_cells = 2 * n_vertices - 4                                    # a closed triangulated sphere: V - E + F = 2
    assert topology.get("TopologyType") == "Triangle" and int(topology.get("NumberOfElements")) == n_cells
    assert geometry.get("GeometryType") == "XYZ"
    datasets = {}
    for item, shape in ((topology.find("DataItem"), (n_cells, 3)), (geometry.find("DataItem"), (n_vertices, 3))):
        assert tuple(int(n) for n in item.get("Dimensions").split()) == shape
        name, dataset = item.text.strip().split(":")
        assert name == "ico.mesh.00000.h5"
        datasets[dataset] = shape
    with h5py.File(os.path.join(out, "ico.mesh.00000.h5"), "r") as h5:
        assert all(h5[dataset].shape == shape for dataset, shape in datasets.items())


# ------------------------------------------------------------------ restarting a run

def _rain(t):
    """Precipitation that grows with time: a restart needs the model time as well as the heights."""
    return 1.0 + 4.0 * t


def _landscape(sp):
    """Stream power with Yuan deposition and uplift, and linear hillslope creep."""
    ed = ErosionDepositionPrecipitation(sp, precipitation=_rain, m=0.5, n=1.0, d=0.0, erodibility=1.0, G=1.0,
                                        uplift=1.0e-2 * sp.mask.sym[0])
    hill = HillslopeDiffusion(sp, diffusivity=1.0e-2)
    hill.solver.tolerance = 1.0e-10
    return ed, hill


def _advance(ed, hill, dt, steps):
    for _ in range(steps):
        ed.solve(timestep=dt)
        hill.solve(timestep=dt)


def test_a_restarted_run_follows_the_run_that_never_stopped(tmp_path):
    """N steps, ``write_output``, ``ModelOutput.load`` into a fresh model, M steps: the N + M steps of one run.

    The state is the heights and the model time: deposition and uplift change only the heights
    (there is no sediment layer), and first-order creep keeps no history beyond them.
    """
    out = shared_path(tmp_path)
    N, M, dt = 3, 3, 0.05                                           # below the fluvial estimate_dt, ~0.067
    x, y = hex_points(1.0, 0.5, 0.05, jitter=0.4)
    sp = point_surface(x, y, x < 1e-9, lambda x, y: 0.1 * x + 0.02 * np.sin(7 * y), downhill_neighbours=2)
    ed, hill = _landscape(sp)
    # steps 0 and N + M are saved too, so load(N) and time(N) must pick the middle one
    quagmire3.write_output(sp, "landscape", 0, time=ed.time, outputPath=out)
    _advance(ed, hill, dt, N)
    quagmire3.write_output(sp, "landscape", N, time=ed.time, outputPath=out)
    coords, h_saved = gather(sp, sp.topography)
    _advance(ed, hill, dt, M)
    _, h_run = gather(sp, sp.topography)
    quagmire3.write_output(sp, "landscape", N + M, time=ed.time, outputPath=out)

    saved = quagmire3.ModelOutput("landscape", outputPath=out, downhill_neighbours=2)
    assert saved.steps == [0, N, N + M]
    sp2 = saved.load(N)
    ed2, hill2 = _landscape(sp2)
    ed2.time = saved.time(N)
    assert ed2.time == pytest.approx(N * dt, rel=1.0e-15)
    coords2, h_loaded = gather(sp2, sp2.topography)
    assert np.array_equal(coords2, coords) and np.array_equal(h_loaded, h_saved)
    _advance(ed2, hill2, dt, M)
    _, h_restart = gather(sp2, sp2.topography)

    relief = np.ptp(h_run)
    assert np.max(np.abs(h_run - h_saved)) > 0.01 * relief         # the last M steps change the surface ...
    # ... and the restart takes the same path: the creep solves stop at 1e-10, and the reloaded mesh
    # numbers its nodes differently, so the two runs differ only in round-off
    assert np.max(np.abs(h_restart - h_run)) < 1.0e-9 * relief
    assert ed2.time == pytest.approx(ed.time, rel=1.0e-15)


# ------------------------------------------------------------------ helpers

def test_lonlat_round_trip():
    lon = np.array([-170.0, -45.0, 0.0, 30.0, 179.0])
    lat = np.array([-80.0, -10.0, 0.0, 45.0, 89.0])
    xyz = quagmire3.lonlat_to_xyz(lon, lat, radius=2.0)
    assert np.allclose(np.linalg.norm(xyz, axis=1), 2.0)
    lon2, lat2 = quagmire3.lonlat(xyz)
    assert np.allclose(lon2, lon) and np.allclose(lat2, lat)


def test_interpolate_points():
    rng = np.random.default_rng(3)
    points = rng.uniform(0, 1, size=(400, 2))
    values = 2.0 * points[:, 0] - points[:, 1]
    targets = rng.uniform(0.2, 0.8, size=(50, 2))
    linear = quagmire3.interpolate_points(points, values, targets, method="linear")
    assert np.allclose(linear, 2.0 * targets[:, 0] - targets[:, 1], atol=1e-10)   # exact for a linear field
    nearest = quagmire3.interpolate_points(points, values, points[:5], method="nearest")
    assert np.allclose(nearest, values[:5])


def test_write_geotiff_stores_a_field_on_its_template_grid(tmp_path):
    rasterio = pytest.importorskip("rasterio")                      # the optional "dem" extra
    from rasterio.transform import from_origin

    like, path = (str(tmp_path / f"{name}_{uw.mpi.rank}.tif") for name in ("like", "field"))
    rows, cols, transform = 40, 60, from_origin(110.0, -10.0, 0.5, 0.25)     # west, north, pixel size (degrees)
    with rasterio.open(like, "w", driver="GTiff", height=rows, width=cols, count=1, dtype="int16",
                       crs="EPSG:4326", transform=transform) as dst:
        dst.write(np.zeros((rows, cols), dtype=np.int16), 1)

    def field(transform, rows, cols):
        lon, lat = transform * tuple(np.meshgrid(np.arange(cols) + 0.5, np.arange(rows) + 0.5))   # pixel centres
        return 1.0e3 * np.sin(np.radians(7.0 * lon)) * np.cos(np.radians(11.0 * lat)) + 0.1 * lon

    quagmire3.write_geotiff(path, field(transform, rows, cols), like, nodata=-9999.0)
    with rasterio.open(path) as src:
        assert src.dtypes == ("float32",) and src.nodata == -9999.0
        assert src.crs.to_epsg() == 4326 and src.transform == transform
        assert np.array_equal(src.read(1), field(src.transform, src.height, src.width).astype(np.float32))


def test_deprecated_mesh_aliases_still_work():
    rng = np.random.default_rng(1)
    interior = rng.uniform(0.1, 0.9, size=(200, 2))
    angle = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
    ring = 0.5 + 0.5 * np.column_stack((np.cos(angle), np.sin(angle)))
    xy = np.vstack((interior, ring))
    bmask = np.r_[np.ones(len(interior), bool), np.zeros(len(ring), bool)]
    with pytest.warns(DeprecationWarning, match="DelaunayMesh"):
        mesh = quagmire3.mesh_from_points(xy[:, 0], xy[:, 1], bmask=bmask)
    sp = Quagmire(mesh, downhill_neighbours=1)
    assert gsum((~np.asarray(sp.bmask))[sp._owned]) == len(ring)
