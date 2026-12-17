"""Hard-baseline tests for quagmire3.Quagmire flow routing on underworld3 meshes.

Every assertion is a closed-form or conservation identity:

* nodal areas sum to the area of the meshed polygon, and equal ``ntriw``;
* the node graph is exactly the edge set of the cells, and symmetric;
* on a tilted plane every drop of upstream area leaves through the low edge;
* in a bowl all area drains to the single pit at the bottom;
* upstream integrals are linear;
* RBF smoothing reproduces constants; uphill smoothing preserves the mean;
* swamp filling removes every pit and never lowers the surface.

Run with ``pytest tests/`` (serial) or ``mpiexec -n 2 pytest tests/``.
"""

import os
import sys

import numpy as np
import pytest
import sympy

import underworld3 as uw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from quagmire3 import Quagmire, ntriw  # noqa: E402

pytestmark = pytest.mark.level_1


def _global_sum(values):
    return uw.mpi.comm.allreduce(float(np.sum(values)))


@pytest.fixture(scope="module")
def box():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(2.0, 1.0), cellSize=0.08)
    return Quagmire(mesh, downhill_neighbours=1)


@pytest.fixture(scope="module")
def disc():
    mesh = uw.meshing.Annulus(radiusOuter=5.0, radiusInner=0.0, cellSize=0.3)
    return Quagmire(mesh, downhill_neighbours=2)


@pytest.mark.tier_a
def test_nodal_area_sums_to_box_area(box):
    owned = box._var_index
    assert _global_sum(box.nodal_area.array[owned, 0, 0]) == pytest.approx(2.0, rel=1.0e-12)


@pytest.mark.tier_a
def test_nodal_area_matches_ntriw(box):
    if uw.mpi.size > 1:
        pytest.skip("ntriw sees only local cells; compared in serial")
    coords = np.asarray(box.topography.coords)
    area, _ = ntriw(coords[:, 0], coords[:, 1], box.simplices)
    assert np.allclose(area, box.nodal_area.array[:, 0, 0], rtol=1.0e-12, atol=0.0)


@pytest.mark.tier_a
def test_node_graph_is_cell_edge_set(box):
    cells = box._cells
    edges = np.vstack([cells[:, [0, 1]], cells[:, [1, 2]], cells[:, [2, 0]]])
    expected = {tuple(sorted(e)) for e in edges}

    nn, count = box.natural_neighbours, box.natural_neighbours_count
    found = {tuple(sorted((i, j))) for i in range(box.npoints) for j in nn[i, 1:count[i]]}
    assert found == expected


@pytest.mark.tier_a
@pytest.mark.parametrize("neighbours", [1, 2, 3])
def test_plane_drains_through_low_edge(box, neighbours):
    box.downhill_neighbours = neighbours
    x, _ = box.mesh.X
    box.set_topography(1.0 + x)

    outflow = box.identify_outflow_points()
    assert np.allclose(np.asarray(box.topography.coords)[outflow, 0], 0.0, atol=1.0e-12)
    assert box.identify_global_low_points() == 0
    assert _global_sum(box.upstream_area.array[outflow, 0, 0]) == pytest.approx(2.0, rel=1.0e-9)


@pytest.mark.tier_a
def test_bowl_drains_to_single_pit(disc):
    x, y = disc.mesh.X
    disc.set_topography(1.0 + x**2 + y**2)
    total = _global_sum(disc.nodal_area.array[disc._var_index, 0, 0])

    assert disc.identify_global_low_points() == 1
    pit = disc.identify_low_points()
    pit_area = _global_sum(disc.upstream_area.array[pit, 0, 0])
    assert pit_area == pytest.approx(total, rel=1.0e-9)
    if pit.size:
        assert np.allclose(np.asarray(disc.topography.coords)[pit], 0.0, atol=1.0e-12)


@pytest.mark.tier_a
def test_upstream_integral_is_linear(disc):
    x, y = disc.mesh.X
    disc.set_topography(1.0 - sympy.sqrt(x**2 + y**2) / 5.0 + 0.05 * sympy.sin(3 * x))
    Q = disc.upstream_integral(3.0, name="Q_linear")
    assert np.allclose(Q.array[:, 0, 0], 3.0 * disc.upstream_area.array[:, 0, 0], rtol=1.0e-12)


@pytest.mark.tier_a
def test_rbf_smoothing_reproduces_constants(disc):
    smooth = disc.rbf_smoothing(2.5, iterations=3, name="rbf_const")
    assert np.allclose(smooth.array[:, 0, 0], 2.5, rtol=1.0e-12)


@pytest.mark.tier_a
def test_uphill_smoothing_preserves_mean(disc):
    x, y = disc.mesh.X
    disc.set_topography(1.0 - sympy.sqrt(x**2 + y**2) / 5.0 + 0.05 * sympy.sin(3 * x))
    data = disc._graph_values(disc.topography)
    smooth = disc._uphill_smoothing(data, its=3)
    assert disc._global_mean(smooth) == pytest.approx(disc._global_mean(data), rel=1.0e-12)


@pytest.mark.tier_b
def test_swamp_fill_removes_pits_and_never_lowers(disc):
    x, y = disc.mesh.X
    disc.set_topography(1.0 + 0.1 * (x + 5.0) - 0.5 * sympy.exp(-((x - 1.0) ** 2 + y**2) / 0.5))
    assert disc.identify_global_low_points() > 0
    before = np.array(disc.topography.array[:, 0, 0])

    disc.low_points_swamp_fill()

    assert disc.identify_global_low_points() == 0
    assert np.all(disc.topography.array[:, 0, 0] >= before - 1.0e-14)


# ---------------------------------------------------------------------------
# Surfaces embedded in 3-D (SphericalManifold, mesh.extract_surface)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def sphere():
    mesh = uw.meshing.SphericalManifold(radius=1.0, cellSize=0.1)
    return Quagmire(mesh, downhill_neighbours=2, base_level=0.0)


@pytest.mark.tier_a
def test_sphere_nodal_area_matches_cell_areas(sphere):
    dm = sphere.mesh.dm
    c_start, c_end = dm.getHeightStratum(0)
    cell_area = sum(dm.computeCellGeometryFVM(c)[0] for c in range(c_start, c_end))
    total = _global_sum(sphere.nodal_area.array[sphere._var_index, 0, 0])
    assert total == pytest.approx(uw.mpi.comm.allreduce(cell_area), rel=1.0e-12)


@pytest.mark.tier_a
def test_sphere_drains_everything_to_the_sea(sphere):
    """h = z with sea level 0: the northern hemisphere drains south into the sea,
    no land pits, and every bit of area ends at a sea (sink) node."""
    _, _, z = sphere.mesh.X
    sphere.set_topography(z)
    total = _global_sum(sphere.nodal_area.array[sphere._var_index, 0, 0])

    outflow = sphere.identify_outflow_points()
    assert sphere.identify_global_low_points() == 0
    assert np.all(np.asarray(sphere.topography.coords)[outflow, 2] <= 1.0e-12)
    assert _global_sum(sphere.upstream_area.array[outflow, 0, 0]) == pytest.approx(total, rel=1.0e-9)


@pytest.mark.tier_b
def test_sphere_slope_is_the_surface_gradient(sphere):
    """|grad_s z| = sin(colatitude) on the unit sphere; P1 projection error O(h)."""
    _, _, z = sphere.mesh.X
    sphere.set_topography(z)
    xyz = np.asarray(sphere.topography.coords)
    exact = np.sqrt(1.0 - np.clip(xyz[:, 2] / np.linalg.norm(xyz, axis=1), -1, 1) ** 2)
    band = np.abs(xyz[:, 2]) < 0.8      # away from the poles, where |grad z| has a kink-free maximum
    assert np.abs(sphere.slope.array[band, 0, 0] - exact[band]).max() < 0.05


@pytest.mark.tier_a
def test_extracted_surface_has_no_boundary():
    """A closed surface cut from a shell inherits the shell's boundary label on its
    cells; it must not be read as a boundary of the surface."""
    shell = uw.meshing.SphericalShell(radiusOuter=1.0, radiusInner=0.55, cellSize=0.2)
    sp = Quagmire(shell.extract_surface("Upper"), downhill_neighbours=1)
    assert np.all(sp.bmask)


@pytest.mark.tier_a
def test_extracted_shell_surface_is_closed():
    """The outer surface of a shell is a closed sphere: every outer boundary face
    becomes a surface cell, and V - E + F = 2 (no hole along the gmsh seam)."""
    shell = uw.meshing.SphericalShell(radiusOuter=1.0, radiusInner=0.55, cellSize=0.2)
    dm = shell.dm
    f_start, f_end = dm.getHeightStratum(1)
    outer = sum(1 for f in range(f_start, f_end)
                if dm.getSupportSize(f) == 1 and np.linalg.norm(dm.computeCellGeometryFVM(f)[1]) > 0.8)

    surface = shell.extract_surface("Upper")
    sdm = surface.dm
    counts = [np.diff(sdm.getDepthStratum(d))[0] for d in range(3)]
    if uw.mpi.size == 1:
        assert counts[2] == outer
        assert counts[0] - counts[1] + counts[2] == 2
