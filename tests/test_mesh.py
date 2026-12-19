"""2. Building the surface: meshes, outflow boundaries, spheres, writing and reloading, the mesh helpers.

* nodal areas sum to the area of the domain and equal ``ntriw``; the node graph is the cell edge set;
* the outflow boundary: ``All_Boundaries`` by default, ``outflow_boundaries=[...]``, or the
  ``"Outflow"`` points of a point-cloud mesh (``DelaunayMesh``);
* spheres: nodal areas equal the cell areas; a surface cut from a shell is closed;
* a surface and its fields survive ``write_timestep`` and a reload, boundary labels included;
* a surface that moves with the material (``mesh.deform`` + ``update_geometry``) is the surface
  built on the moved mesh;
* ``lonlat_to_xyz``, ``lonlat``, ``interpolate_points``, and the deprecated aliases of
  underworld3's mesh functions.
"""

import os

import numpy as np
import pytest
import sympy
import underworld3 as uw

import quagmire3
from quagmire3 import Quagmire, ntriw
from _helpers import gsum, gmax, shared_path, hex_points, point_surface, gather

pytestmark = pytest.mark.level_1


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
    with pytest.warns(DeprecationWarning, match="icosahedral_points"):
        points = quagmire3.icosahedral_points(2)
    assert points.shape == (162, 3)                                   # 10 * 4**2 + 2
    assert np.array_equal(points, uw.meshing.icosahedral_points(2))
