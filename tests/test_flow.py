"""3. Flow routing: the river network that the models run on (``quagmire3.flow``).

Closed-form or conservation baselines:

* on a tilted plane all upstream area leaves through the low edge (1, 2, 3 receivers), and the
  steepest receiver is straight downslope, with the plane's slope as ``downstream_slope``;
* in a bowl all area drains to the single pit;
* upstream integrals are linear, and the integral of 1 is the drainage area;
* the KSP solve, its two block solves and Quagmire's cascade agree, down- and uphill;
* the flow levels of a hand-made network, and of a tilted plane (level = hops below the divide),
  and their exact block solves;
* the topological block preconditioner solves its rank's block exactly, and the KSP it
  preconditions gives the plane's drainage area (the area of the row above), on any partition;
* receivers equal a full sort of each node's neighbours (both rules, ties included);
* catchments label every node and add up to the surface;
* uphill propagation carries the largest source value up a plane's rows;
* the flat top of a cone is flat and its flanks are not;
* swamp filling removes every pit, never lowers the surface, and fills a crater to its spill level;
* patch filling without smoothing moves only the pits, to (1 - f) lowest + f highest neighbour;
  with smoothing it never lowers, stays local and removes the pits;
* flood filling lifts a pit's catchment by the pit's depth below its nearest neighbour;
* least-cost depression routing leaves no pit, sends all area out, and follows the bed of a dammed
  valley where filling cuts straight across it; an outflow mask (a lagoon) is a sink;
* on an exactly flat floor with one outlet, the flat gradients gather the flow along its middle;
* breaching cuts a road embankment where the valley crosses it, within the depth limit given;
* smoothing reproduces constants and uphill smoothing keeps the mean; on a plane, downhill
  smoothing shifts a linear field by the nodes above, uphill smoothing by the receiver below;
* on a sphere with a sea level all area ends in the sea;
* ``upstream_area`` and ``slope`` are never stale after a topography change.
"""

import numpy as np
import pytest
import sympy
import underworld3 as uw
from petsc4py import PETSc

from quagmire3 import Quagmire
from quagmire3.flow import FlowLevels, TopologicalBlockPC
from _helpers import gsum, gmax, hex_points, disc_surface, point_surface, gather, fill_pits

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]

DX = 0.05


def _rough(x, y):
    return 1.0 - np.hypot(x, y) + 0.02 * np.sin(9 * x) * np.cos(7 * y)


def _terraced(x, y):
    return np.round(np.maximum(1.0 - np.hypot(x, y), 0.6), 2)        # flats: every choice made by the tie key


@pytest.fixture(scope="module")
def box():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(2.0, 1.0), cellSize=0.08)
    return Quagmire(mesh, downhill_neighbours=1)


@pytest.fixture(scope="module")
def disc():
    mesh = uw.meshing.Annulus(radiusOuter=5.0, radiusInner=0.0, cellSize=0.3)
    return Quagmire(mesh, downhill_neighbours=2)


@pytest.fixture(scope="module")
def plane():
    """h = 0.1 x on a hexagonal lattice draining to x = 0: each receiver is the next node down its row."""
    x, y = hex_points(1.0, 0.5, DX)
    return point_surface(x, y, x < 1e-9, downhill_neighbours=1)


def _tilt(sp, dug=(), neighbours=1):
    """Reset the plane, with the nodes at the points ``dug`` lowered into single-node pits."""
    sp.downhill_neighbours = neighbours
    c = np.asarray(sp.topography.coords)
    h = 0.1 * c[:, 0]
    for px, py in dug:
        h[np.hypot(c[:, 0] - px, c[:, 1] - py) < 1e-6] -= 0.01      # pits above ref_height = 0
    sp.set_topography(h)


def _rows(coords):
    """Node indices of each row of the lattice, from the top of the row (largest x) down."""
    y = np.round(coords[:, 1], 9)
    return [np.where(y == v)[0][np.argsort(-coords[y == v, 0])] for v in np.unique(y)]


def _runs_above(sp, values):
    """Per graph node: the owned nodes unbroken above it in its row (this rank's block of the
    network), as a count and as the sum of ``values`` over them and the node."""
    count, total = np.zeros(sp.npoints, dtype=int), np.zeros(sp.npoints)
    for row in _rows(sp.coords):
        k, acc = 0, 0.0
        for i in row:
            if not sp._owned_mask[i]:
                k, acc = 0, 0.0
                continue
            count[i], total[i] = k, acc + values[i]
            k, acc = k + 1, acc + values[i]
    return count, total


# ------------------------------------------------------------------ drainage

def test_defaults():
    import inspect
    p = inspect.signature(Quagmire.__init__).parameters
    assert p["neighbour_rule"].default == "slope"
    assert p["flow_solver"].default == "ksp"
    assert p["flow_pc"].default == "auto"


@pytest.mark.parametrize("neighbours", [1, 2, 3])
def test_plane_drains_through_low_edge(box, neighbours):
    box.downhill_neighbours = neighbours
    x, _ = box.mesh.X
    box.set_topography(1.0 + x)
    outflow = box.identify_outflow_points()
    assert np.allclose(np.asarray(box.topography.coords)[outflow, 0], 0.0, atol=1.0e-12)
    assert box.identify_global_low_points() == 0
    assert gsum(box.upstream_area.array[outflow, 0, 0]) == pytest.approx(2.0, rel=1.0e-9)


def test_steepest_receiver_and_downstream_slope_on_a_plane():
    x, y = hex_points(1.0, 0.5, 0.05)
    sp1 = point_surface(x, y, x < 1e-9, lambda x, y: 0.1 * x, downhill_neighbours=1)
    sp3 = point_surface(x, y, x < 1e-9, lambda x, y: 0.1 * x, downhill_neighbours=3)
    inner = sp1._owned[np.asarray(sp1.bmask)[sp1._owned]]
    down = sp1.down_neighbour[1]
    assert gmax(np.abs(sp1.coords[down][inner, 1] - sp1.coords[inner, 1])) < 1e-9   # straight downslope
    s1, s3 = sp1.downstream_slope(), sp3.downstream_slope()
    assert gmax(np.abs(s1[inner] - 0.1)) < 1e-9
    assert gmax(np.abs(s3[inner] - s1[inner])) < 1e-12       # the steepest slope does not depend on N
    weighted = sp3.downstream_slope(kind="weighted")
    assert gmax(weighted[inner] - s3[inner]) <= 1e-12         # a weighted mean is never steeper
    with pytest.raises(ValueError):
        sp3.downstream_slope(kind="mean")


def test_bowl_drains_to_a_single_pit(disc):
    x, y = disc.mesh.X
    disc.set_topography(1.0 + x**2 + y**2)
    total = gsum(disc.nodal_area.array[disc._var_index, 0, 0])
    assert disc.identify_global_low_points() == 1
    pit = disc.identify_low_points()
    assert gsum(disc.upstream_area.array[pit, 0, 0]) == pytest.approx(total, rel=1.0e-9)
    if pit.size:
        assert np.allclose(np.asarray(disc.topography.coords)[pit], 0.0, atol=1.0e-12)


def test_upstream_integrals(disc):
    x, y = disc.mesh.X
    disc.set_topography(1.0 - sympy.sqrt(x**2 + y**2) / 5.0 + 0.05 * sympy.sin(3 * x))
    A = disc.upstream_area.array[:, 0, 0]
    one = disc.upstream_integral(1.0, name="Q_one")
    assert np.allclose(one.array[:, 0, 0], A, rtol=1.0e-10)
    three = disc.upstream_integral(3.0, name="Q_three")
    assert np.allclose(three.array[:, 0, 0], 3.0 * A, rtol=1.0e-10)
    # a sympy expression and a MeshVariable of the same field give the same integral
    f = 1.0 + x**2
    fvar = uw.discretisation.MeshVariable("f_int", disc.mesh, 1, degree=1)
    fvar.array[:, 0, 0] = np.asarray(uw.function.evaluate(f, fvar.coords)).reshape(-1)
    a = disc.upstream_integral(f, name="Q_expr").array[:, 0, 0]
    b = disc.upstream_integral(fvar, name="Q_var").array[:, 0, 0]
    assert np.allclose(a, b, rtol=1.0e-8)
    c = disc.upstream_integral(f + 2 * fvar.sym[0], name="Q_sum").array[:, 0, 0]
    assert np.allclose(c, 3.0 * a, rtol=1.0e-8)                         # linear


# ------------------------------------------------------------------ solvers

@pytest.mark.parametrize("N", [1, 3])
def test_flow_solvers_agree(N):
    sp = disc_surface(_rough, dx=0.04, downhill_neighbours=N)
    v = np.asarray(sp.area) * (1.0 + np.asarray(sp.coords)[:, 0] ** 2)
    o = sp._owned
    for uphill in (False, True):
        sp.flow_pc = "topological"
        a, its = sp.cumulative_flow(v, uphill=uphill, return_iterations=True, method="ksp")
        sp.flow_pc = "ilu"
        b, its_ilu = sp.cumulative_flow(v, uphill=uphill, return_iterations=True, method="ksp")
        c, hops = sp.cumulative_flow(v, uphill=uphill, return_iterations=True, method="cascade")
        scale = gmax(np.abs(c[o]))
        assert gmax(np.abs(a[o] - b[o])) < 1e-10 * scale
        assert gmax(np.abs(a[o] - c[o])) < 1e-7 * scale
        if uw.mpi.size == 1:
            assert its == 1                                    # exact block solve in flow order
        assert its <= its_ilu and its < hops
    sp.flow_pc = "auto"
    _, _ = sp.cumulative_flow(v, return_iterations=True, warm_start="w")
    _, its = sp.cumulative_flow(v, return_iterations=True, warm_start="w")
    assert its == 0                                            # warm start from the answer
    assert sp.flow_stats["fallbacks"] == 0


def test_flow_levels_after_two_cascade_rebuilds():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=DX)
    sp = Quagmire(mesh, flow_solver="cascade", flow_pc="topological")
    x, y = mesh.X
    sp.set_topography(x)
    sp.cumulative_flow(sp.area, method="ksp")       # cache the levels for x

    sp.set_topography(y)                           # change receivers without using the levels
    sp.set_topography(2 * y)                       # reuse the receivers of y
    area, its = sp.cumulative_flow(sp.area, method="ksp", return_iterations=True)
    assert sp.flow_stats["fallbacks"] == 0
    assert its == 1 or uw.mpi.size > 1
    expected = sp.cumulative_flow(sp.area, method="cascade")
    o = sp._owned
    assert gmax(np.abs(area[o] - expected[o])) < 1e-7 * gmax(np.abs(expected[o]))


def test_flow_levels_of_a_known_network():
    # 0, 1 -> 2 -> 3 -> 4 (sink), 5 -> 3
    levels = FlowLevels(np.array([[2, 2, 3, 4, 4, 3]]), np.ones(6, dtype=bool))
    assert [sorted(levels.src[e]) for e in levels.levels] == [[0, 1, 5], [2], [3]]
    w = levels.weights(np.ones((1, 6)))
    assert np.array_equal(levels.solve_down(np.ones(6), w), [1, 1, 3, 5, 6, 1])       # nodes upstream
    assert np.array_equal(levels.solve_up(np.ones(6), w), [4, 4, 3, 2, 1, 3])         # nodes downstream
    # two receivers: 0 sends 1/4 to 1 and 3/4 to 2, which both drain to the sink 3
    rec = np.array([[1, 3, 3, 3], [2, 3, 3, 3]])
    down_weights = np.array([[0.25, 0.5, 0.5, 1.0], [0.75, 0.5, 0.5, 0.0]])
    levels = FlowLevels(rec, np.ones(4, dtype=bool))
    a = levels.solve_down(np.ones(4), levels.weights(down_weights))
    assert np.allclose(a, [1.0, 1.25, 1.75, 4.0], rtol=0, atol=1e-15)
    # node 2 owned by another rank: the paths through it leave this block
    levels = FlowLevels(rec, np.array([True, True, False, True]))
    a = levels.solve_down(np.ones(4), levels.weights(down_weights))
    assert np.allclose(a, [1.0, 1.25, 1.0, 2.25], rtol=0, atol=1e-15)
    with pytest.raises(RuntimeError):
        FlowLevels(np.array([[1, 0]]), np.ones(2, dtype=bool))


def test_flow_levels_follow_the_plane(plane):
    _tilt(plane)
    levels = FlowLevels([plane.down_neighbour[1]], plane._owned_mask)
    level = np.full(plane.npoints, -1)
    for l, e in enumerate(levels.levels):
        level[levels.src[e]] = l
    count, total = _runs_above(plane, plane.area)
    # nodes on the flat outflow edge also take water from along the edge: no row closed form
    interior = plane._owned_mask & np.asarray(plane.bmask)
    edge = interior & plane._owned_mask[plane.down_neighbour[1]]      # receiver on this rank
    assert gsum(level[edge] != count[edge]) == 0                              # hops below the top
    assert gsum(level[interior & ~edge] != -1) == 0
    a = levels.solve_down(plane.area, levels.weights(plane.down_weights))
    assert gmax(np.abs(a - total)[interior]) < 1e-12


def _to_vec(sp, values):
    vec = sp.dm.createGlobalVector()
    sp.lvec.setArray(values)
    sp.dm.localToGlobal(sp.lvec, vec, addv=PETSc.InsertMode.INSERT_VALUES)
    return vec


def _to_graph(sp, vec):
    sp.dm.globalToLocal(vec, sp.lvec)
    return sp.lvec.array.copy()


def test_topological_block_pc_on_the_plane(plane):
    _tilt(plane)
    nodes, owned = np.arange(plane.npoints), plane._owned_mask
    rec = plane.down_neighbour[1]
    edge = owned & owned[rec] & (rec != nodes)
    interior = owned & np.asarray(plane.bmask)
    _, block_area = _runs_above(plane, plane.area)
    v = _to_vec(plane, plane.area)
    for uphill in (False, True):
        pc = TopologicalBlockPC(plane, uphill=uphill)
        down, up = v.duplicate(), v.duplicate()
        (pc.applyTranspose if uphill else pc.apply)(None, v, down)          # (I - D_pp) a = v
        (pc.apply if uphill else pc.applyTranspose)(None, v, up)            # (I - D_pp^T) b = v
        a, b = _to_graph(plane, down), _to_graph(plane, up)
        assert gmax(np.abs(a - block_area)[interior]) < 1e-12
        inflow = np.zeros(plane.npoints)
        np.add.at(inflow, rec[edge], a[edge])
        assert gmax(np.abs(a - inflow - plane.area)[owned]) < 1e-12
        assert gmax(np.abs(b - np.where(edge, b[rec], 0.0) - plane.area)[owned]) < 1e-12
    # as the KSP's preconditioner, on any partition: the drainage area of the row above
    plane.flow_pc = "topological"
    try:
        fallbacks = plane.flow_stats["fallbacks"]
        area, its = plane.cumulative_flow(plane.area, method="ksp", return_iterations=True)
        assert plane.flow_stats["fallbacks"] == fallbacks
        assert its == 1 or uw.mpi.size > 1
    finally:
        plane.flow_pc = "auto"
    coords, A, cell = gather(plane, area, plane.area)
    expected = np.zeros_like(A)
    for row in _rows(coords):
        expected[row] = np.cumsum(cell[row])
    inner = coords[:, 0] > 1e-9
    assert np.allclose(A[inner], expected[inner], rtol=1e-10, atol=0)      # the KSP stops at rtol 1e-12
    assert gsum(area[plane.outflow_points]) == pytest.approx(0.5, rel=1e-10)


def _reference_receivers(sp):
    """A full lexicographic sort of every neighbour row (the original implementation)."""
    nodes = np.arange(sp.npoints)
    nn, h = sp.natural_neighbours, sp._height
    nheight = h[nn]
    nheight[~sp.natural_neighbours_mask] = np.finfo(float).max
    if sp.neighbour_rule == "slope":
        distance = np.linalg.norm(sp.coords[nn] - sp.coords[:, None, :], axis=2)
        drop = h[:, None] - h[nn]
        slope = np.where(distance > 0.0, drop / np.where(distance > 0.0, distance, 1.0), 0.0)
        slope[~sp.natural_neighbours_mask] = -np.inf
        order = np.lexsort((sp._tie_key[nn], -slope), axis=-1)
    else:
        order = np.lexsort((sp._tie_key[nn], nheight), axis=-1)
    self_rank = np.where(order == 0)[1]
    index1 = nn[nodes, order[:, 0]]
    result = {1: index1}
    for n in range(2, sp.downhill_neighbours + 1):
        index_n = nn[nodes, order[:, min(n - 1, order.shape[1] - 1)]]
        index_n[self_rank < n] = index1[self_rank < n]
        result[n] = index_n
    return result


@pytest.mark.parametrize("rule", ["slope", "height"])
@pytest.mark.parametrize("N,height", [(1, _rough), (3, _rough), (2, _terraced)], ids=["N1-rough", "N3-rough",
                                                                                     "N2-terraced"])
def test_receivers_equal_a_full_sort(rule, N, height):
    sp = disc_surface(height, downhill_neighbours=N, neighbour_rule=rule)
    reference = _reference_receivers(sp)
    for n in reference:
        assert np.array_equal(np.asarray(sp.down_neighbour[n])[sp._owned], reference[n][sp._owned])


def test_routing_weights_sum_to_one():
    sp = disc_surface(_rough, downhill_neighbours=3)
    assert np.allclose(sp.down_weights.sum(axis=0), 1.0)
    assert np.all(sp.down_weights >= 0.0)


# ------------------------------------------------------------------ catchments and pits

def test_catchments_partition_the_surface():
    sp = disc_surface(_rough, downhill_neighbours=2)
    label, n = sp.catchments(name="catch_test")
    values = np.asarray(label.array[sp._var_index, 0, 0])
    assert 0 < n <= gsum((~np.asarray(sp.bmask))[sp._owned])           # one label per outlet sink
    assert np.all(values >= 0) and np.all(values < n)                 # every node drains to a labelled outlet
    area = np.asarray(sp.nodal_area.array[sp._var_index, 0, 0])
    per_label = np.bincount(values.astype(int), weights=area, minlength=n)
    per_label = uw.mpi.comm.allreduce(per_label) if uw.mpi.size > 1 else per_label
    assert per_label.sum() == pytest.approx(gsum(area), rel=1e-12)


def test_swamp_fill_removes_pits_and_never_lowers(disc):
    x, y = disc.mesh.X
    disc.set_topography(1.0 + 0.1 * (x + 5.0) - 0.5 * sympy.exp(-((x - 1.0) ** 2 + y**2) / 0.5))
    assert disc.identify_global_low_points() > 0
    before = np.array(disc.topography.array[:, 0, 0])
    disc.low_points_swamp_fill()
    assert disc.identify_global_low_points() == 0
    assert np.all(disc.topography.array[:, 0, 0] >= before - 1.0e-14)


def test_swamp_fill_reaches_the_spill_level():
    """A ring-shaped crater breached to 0.6 of its rim height fills to 0.6."""
    x, y = hex_points(2.0, 2.0, 0.025)
    x, y = x - 1.0, y - 1.0

    def crater(x, y):
        r, theta = np.hypot(x, y), np.arctan2(y, x)
        return np.exp(-((r - 0.5) ** 2) / 0.04) * (1.0 - 0.4 * np.exp(-theta**2 / 0.09))

    edge = (np.abs(x) > 1 - 1e-9) | (np.abs(y) > 1 - 1e-9)
    sp = point_surface(x, y, edge, crater, downhill_neighbours=2)
    h0 = sp._graph_values(sp.topography).copy()
    fill_pits(sp)
    assert sp.identify_global_low_points(ref_height=-1e300) == 0
    _, h, h_orig = gather(sp, sp.topography, h0)
    level = h[h - h_orig > 1e-9].max()
    assert abs(level - 0.6) < 2e-2


@pytest.mark.parametrize("neighbours", [1, 2])
def test_uphill_propagation_along_the_rows(plane, neighbours):
    _tilt(plane, neighbours=neighbours)              # the steepest receiver is the same for both
    c = np.asarray(plane.topography.coords)
    first = (c[:, 0] > 0.3 - 1e-9) & (c[:, 0] < 0.35 - 1e-9)       # each row's first node from x = 0.3 up
    second = (c[:, 0] > 0.6 - 1e-9) & (c[:, 0] < 0.65 - 1e-9)
    points = np.concatenate((np.where(first)[0], np.where(second)[0]))
    for v1, v2 in ((2.0, 5.0), (5.0, 2.0)):
        values = np.concatenate((np.full(first.sum(), v1), np.full(second.sum(), v2)))
        label = plane.uphill_propagation(points, values, fill=-1.0, name=f"up_{neighbours}_{int(v1)}")
        coords, got = gather(plane, label)
        x = coords[:, 0]
        expected = np.where(x > 0.6 - 1e-9, max(v1, v2), np.where(x > 0.3 - 1e-9, v1, -1.0))
        assert np.array_equal(got, expected)            # the largest value that reaches a node wins


def test_identify_flat_spots():
    """A cone with a flat top at r < 0.5: the top is flat, the flanks are not."""
    sp = disc_surface(lambda x, y: np.minimum(1.0 - np.hypot(x, y), 0.5), downhill_neighbours=2)
    own = sp._var_index
    r = np.hypot(*np.asarray(sp.topography.coords)[own].T)
    flat = np.zeros(sp.topography.coords.shape[0], dtype=bool)
    flat[sp.identify_flat_spots()] = True
    flat = flat[own]
    # the smoothed slope puts the edge of the flat top at r ~ 0.39: margins of 3 spacings inside, 1 outside
    assert gsum(~flat & (r < 0.5 - 3 * DX)) == 0
    assert gsum(flat & (r > 0.5 + DX)) == 0
    assert gsum(sp.identify_flat_spots(threshold=0.0).size) == 0                  # slopes are >= 0
    assert gsum(sp.identify_flat_spots(threshold=2.0).size) == gsum(own.size)


PITS = ((0.3, 4 * 0.5 / 12), (0.5, 6 * 0.5 / 12), (0.7, 8 * 0.5 / 12))         # nodes of even rows


def test_patch_fill_moves_only_the_pits(plane):
    """Lowest neighbour 0.1 (x - DX), highest 0.1 (x + DX): at f = 1/4 the pit goes to 0.1 (x - DX/2)."""
    _tilt(plane, PITS)
    assert plane.identify_global_low_points() == len(PITS)
    plane.low_points_local_patch_fill(smoothing_steps=0, fraction=0.25)
    assert plane.identify_global_low_points() == 0
    coords, h = gather(plane, plane.topography)
    pit = np.zeros(len(h), dtype=bool)
    for px, py in PITS:
        pit |= np.hypot(coords[:, 0] - px, coords[:, 1] - py) < 1e-6
    assert np.allclose(h, 0.1 * coords[:, 0] - np.where(pit, 0.1 * DX / 2, 0.0), rtol=0, atol=1e-14)


def test_patch_fill_with_smoothing(plane):
    """The smoothing works per rank, so only partition-free properties: never lower, local, pits gone."""
    _tilt(plane, PITS)
    _, h0 = gather(plane, plane.topography)
    plane.low_points_local_patch_fill()
    coords, h = gather(plane, plane.topography)
    assert np.all(h >= h0)
    far = np.min([np.hypot(coords[:, 0] - px, coords[:, 1] - py) for px, py in PITS], axis=0) > 6 * DX
    assert np.array_equal(h[far], h0[far])          # one smoothing step reaches 3.5 spacings (4.5 on 2 ranks)
    assert plane.identify_global_low_points() == 0


def _crater(x, y):
    return 1.5 - np.abs(np.hypot(x, y) - 0.3)      # one pit at the centre (h = 1.2 + r), ridge at r = 0.3


def test_flood_fill_lifts_the_catchment_of_the_pit():
    """The pit's catchment rises by the pit's depth below its lowest neighbour, the nearest node."""
    sp = disc_surface(_crater, downhill_neighbours=2)
    assert sp.identify_global_low_points() == 1
    coords, h0 = gather(sp, sp.topography)
    r = np.hypot(coords[:, 0], coords[:, 1])
    depth = np.sort(r)[1]
    sp.low_points_local_flood_fill(ref_height=2.0)           # the pit is below ref_height
    assert np.array_equal(gather(sp, sp.topography)[1], h0)
    sp.low_points_local_flood_fill(smoothing_steps=0)
    lift = gather(sp, sp.topography)[1] - h0
    assert np.allclose(lift[r < 0.3 - 2 * DX], depth, rtol=1e-12, atol=0)
    assert np.all(lift[r > 0.3 + 2 * DX] == 0.0)
    assert np.all(np.isclose(lift, depth, rtol=1e-12, atol=0) | (lift == 0.0))


def test_flood_fill_with_smoothing_stays_between_zero_and_the_depth():
    sp = disc_surface(_crater, downhill_neighbours=2)
    coords, h0 = gather(sp, sp.topography)
    r = np.hypot(coords[:, 0], coords[:, 1])
    depth = np.sort(r)[1]
    sp.low_points_local_flood_fill()
    lift = gather(sp, sp.topography)[1] - h0
    # the smoothing averages lifts of 0 and depth with weights that sum to 1
    assert lift.min() >= 0.0 and lift.max() <= depth * (1 + 1e-12)
    assert lift[np.argmin(r)] == pytest.approx(depth, rel=1e-4)
    assert np.any((lift > 0.0) & (lift < 0.99 * depth))
    assert np.all(lift[r > 0.3 + 7 * DX] == 0.0)


# ------------------------------------------------------------------ smoothing

def _dammed_valley(routing, **kw):
    """A valley sloping to the Left edge, dammed by a berm, with a winding bed behind the berm."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0, 0), maxCoords=(2, 1), cellSize=0.03, regular=False)
    sp = Quagmire(mesh, downhill_neighbours=1, outflow_boundaries=["Left"], depression_routing=routing, **kw)
    X = np.asarray(sp.topography.coords)
    x, y = X[:, 0], X[:, 1]
    bed = 0.5 + 0.15 * np.sin(4 * x)
    sp.set_topography(0.2 * x + 0.5 * (y - bed) ** 2 + 0.15 * np.exp(-((x - 0.3) / 0.03) ** 2)
                      - 0.02 * np.exp(-((y - bed) / 0.02) ** 2))
    return sp


def _trunk_offset(sp):
    """Mean distance from the winding bed of the trunk (area > 0.3: the valley above x = 1) behind the berm."""
    o = sp._owned
    c, a = sp.coords[o], sp.cumulative_flow(sp.area)[o]
    trunk = (a > 0.3) & (c[:, 0] > 0.35) & (c[:, 0] < 1.0)
    return gsum(np.abs(c[trunk, 1] - 0.5 - 0.15 * np.sin(4 * c[trunk, 0]))) / max(gsum(trunk), 1)


def test_least_cost_routing_follows_the_bed_through_a_depression():
    sp = _dammed_valley("least_cost")
    o = sp._owned
    assert gsum(len(sp.low_points)) == 0                                  # no pit is left
    area = sp.cumulative_flow(sp.area)
    assert gsum(area[sp.outflow_points]) == pytest.approx(gsum(sp.area[o]), rel=1e-9)
    assert gsum(sp.depression_nodes[o]) > 0                               # the berm dams a depression
    assert np.all(sp.water_level >= sp._height)
    assert gsum(sp.topography.array[sp._var_index, 0, 0]) == pytest.approx(
        gsum(sp._height[o]), rel=1e-12)                                   # the heights are not changed

    filled = _dammed_valley(None)
    for _ in range(20):
        if gsum(len(filled.low_points)) == 0:
            break
        filled.low_points_swamp_fill()
    assert _trunk_offset(sp) < 0.5 * _trunk_offset(filled)                # the fill cuts across


def test_an_outflow_mask_is_a_sink():
    sp = _dammed_valley("least_cost")
    X = np.asarray(sp.topography.coords)
    lagoon = ((X[:, 0] > 0.4) & (X[:, 0] < 0.7)).astype(float)            # a lagoon behind the berm
    sp.set_outflow_mask(lagoon)
    o = sp._owned
    inside = sp._sink_mask
    assert np.all(sp.down_neighbour[1][inside] == np.flatnonzero(inside))   # sinks drain to themselves
    assert np.all(np.asarray(sp.mask.array[sp._var_index, 0, 0])[inside[o]] == 0.0)
    area = sp.cumulative_flow(sp.area)
    assert gsum(area[sp.outflow_points]) == pytest.approx(gsum(sp.area[o]), rel=1e-9)
    east = sp.coords[o, 0] > 0.7
    assert gsum(area[o][inside[o]]) > gsum(sp.area[o][east])               # the valley ends in the lagoon
    sp.set_outflow_mask(0.0)                                              # and the mask comes off again
    assert gsum(sp._sink_mask[o]) == 0


def _flat_floor(flat_routing):
    """A perfectly flat floor in hills, open to the Left edge through one narrow gap at y = 0.5."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0, 0), maxCoords=(2, 1), cellSize=0.03, regular=False)
    sp = Quagmire(mesh, downhill_neighbours=1, outflow_boundaries=["Left"], depression_routing="least_cost",
                  flat_routing=flat_routing)
    X = np.asarray(sp.topography.coords)
    x, y = X[:, 0], X[:, 1]
    h = 1.0 + 2 * np.maximum(np.maximum(np.maximum(0.2 - y, y - 0.8), np.maximum(x - 1.7, 0)), 0)
    gap = (x < 0.3) & (np.abs(y - 0.5) < 0.05)
    sp.set_topography(np.where(x < 0.3, np.where(gap, 1.0 - 0.5 * (0.3 - x), 1.0 + 2 * (0.3 - x)), h))
    return sp


def test_flat_gradients_gather_the_flow_along_the_middle_of_a_flat():
    offsets = {}
    for flat_routing in (None, "gradients"):
        sp = _flat_floor(flat_routing)
        o = sp._owned
        area = sp.cumulative_flow(sp.area)
        assert gsum(len(sp.low_points)) == 0
        assert gsum(area[sp.outflow_points]) == pytest.approx(gsum(sp.area[o]), rel=1e-9)
        c, a = sp.coords[o], area[o]
        streams = (c[:, 0] > 0.5) & (c[:, 0] < 1.4) & (a > 0.05)
        offsets[flat_routing] = gsum(np.abs(c[streams, 1] - 0.5)) / max(gsum(streams), 1)
    assert offsets["gradients"] < 0.06 < offsets[None]


def _embankment(**kw):
    """A valley along y = 0.5 falling to the Left edge, crossed at x = 1 by an embankment whose crest
    is lowest at y = 0.1, away from the valley."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0, 0), maxCoords=(2, 1), cellSize=0.03, regular=False)
    sp = Quagmire(mesh, downhill_neighbours=1, outflow_boundaries=["Left"], depression_routing="least_cost", **kw)
    X = np.asarray(sp.topography.coords)
    x, y = X[:, 0], X[:, 1]
    h = 0.5 * x + 2.0 * (y - 0.5) ** 2
    crest = 1.1 - 0.3 * np.exp(-((y - 0.1) / 0.05) ** 2)
    sp.set_topography(np.where(np.abs(x - 1.0) < 0.04, np.maximum(h, crest), h))
    return sp


def _crossing(sp):
    o = sp._owned
    c, a = sp.coords[o], sp.cumulative_flow(sp.area)[o]
    trunk = (np.abs(c[:, 0] - 1.0) < 0.04) & (a > 0.3)
    return gsum(c[trunk, 1]) / max(gsum(trunk), 1)


def test_breaching_cuts_an_embankment_where_the_valley_crosses_it():
    sp = _embankment()
    assert _crossing(sp) == pytest.approx(0.1, abs=0.05)            # unbreached: over the crest's low point
    h0 = sp._height.copy()
    report = sp.breach_depressions()
    assert report["breached"] > 0 and report["left"] == 0
    assert np.all(sp._height <= h0 + 1e-12)                          # breaching only lowers
    assert gsum(sp.depression_nodes[sp._owned]) == 0                 # nothing is ponded any more
    assert _crossing(sp) == pytest.approx(0.5, abs=0.05)            # cut where the valley crosses

    limited = _embankment()
    report = limited.breach_depressions(max_depth=0.2)
    assert report["left"] > 0 and report["largest_cut"] <= 0.2
    assert gsum(limited.depression_nodes[limited._owned]) > 0        # the embankment stays


def test_smoothing(disc):
    smooth = disc.rbf_smoothing(2.5, iterations=3, name="rbf_const")
    assert np.allclose(smooth.array[:, 0, 0], 2.5, rtol=1.0e-12)
    x, y = disc.mesh.X
    disc.set_topography(1.0 - sympy.sqrt(x**2 + y**2) / 5.0 + 0.05 * sympy.sin(3 * x))
    stream = disc.streamwise_smoothing(disc.topography, its=2, name="stream_h")
    assert np.all(np.isfinite(stream.array[:, 0, 0]))
    data = disc._graph_values(disc.topography)
    assert disc._global_mean(disc._uphill_smoothing(data, its=3)) == pytest.approx(disc._global_mean(data),
                                                                                    rel=1.0e-12)


def test_downhill_smoothing_on_the_plane(plane):
    _tilt(plane)
    x = plane.mesh.X[0]
    const = plane.downhill_smoothing(2.5, its=3, name="dsm_const")
    lin = plane.downhill_smoothing(x, its=2, centre_weight=0.6, name="dsm_lin")
    coords, c3, l2 = gather(plane, const, lin)
    inner = coords[:, 0] > 1e-9
    # an interior node has one donor, of weight 1 (outflow nodes also take water along the edge)
    assert np.allclose(c3[inner], 2.5, rtol=1e-14, atol=0)
    # two steps mix in the nodes DX and 2 DX above with weights 2c(1 - c) and (1 - c)^2
    regular = inner & (coords[:, 0] < 0.975 - 2 * DX + 1e-9)
    assert np.allclose(l2[regular], coords[regular, 0] + 2 * 0.4 * DX, rtol=0, atol=1e-14)


def test_uphill_smoothing_on_the_plane(plane):
    _tilt(plane)
    x = plane.mesh.X[0]
    const = plane.uphill_smoothing(2.5, its=3, name="usm_const")
    lin = plane.uphill_smoothing(x, its=1, centre_weight=0.6, name="usm_lin")
    coords, c3, l1 = gather(plane, const, lin)
    assert np.allclose(c3, 2.5, rtol=1e-14, atol=0)
    # one step: c x + (1 - c) x_receiver, the receiver one hop down the row; then the mean restored
    expected = coords[:, 0].copy()
    for row in _rows(coords):
        hop = -np.diff(coords[row, 0], append=coords[row[-1], 0])
        expected[row] -= 0.4 * hop
    expected *= coords[:, 0].mean() / expected.mean()
    assert np.allclose(l1, expected, rtol=1e-12, atol=0)


# ------------------------------------------------------------------ spheres and stale fields

def test_sphere_drains_everything_to_the_sea():
    mesh = uw.meshing.SphericalManifold(radius=1.0, cellSize=0.15)
    sp = Quagmire(mesh, downhill_neighbours=2, base_level=0.0)
    _, _, z = mesh.X
    sp.set_topography(z)
    total = gsum(sp.nodal_area.array[sp._var_index, 0, 0])
    outflow = sp.identify_outflow_points()
    assert sp.identify_global_low_points() == 0
    assert np.all(np.asarray(sp.topography.coords)[outflow, 2] <= 1.0e-12)
    assert gsum(sp.upstream_area.array[outflow, 0, 0]) == pytest.approx(total, rel=1.0e-9)
    # on the sea the mask is 0 (no erosion), on land 1
    land = np.asarray(sp.topography.coords)[sp._var_index, 2] > 1e-9
    mask = np.asarray(sp.mask.array[sp._var_index, 0, 0])
    assert np.all(mask[land] == 1.0) and np.all(mask[~land] == 0.0)


def test_fields_are_never_stale():
    sp = disc_surface(_rough, downhill_neighbours=2)
    h0 = sp._graph_values(sp.topography)
    for factor in (1.0, 2.0, 3.0):
        with sp.deform_topography():
            sp._write_variable(sp.topography, h0 * factor)
        o = sp._owned
        area = sp.cumulative_flow(sp.area)
        slope = np.linalg.norm(sp._graph.gradient(sp._height), axis=1)
        assert gmax(np.abs(np.asarray(sp.upstream_area.array[:, 0, 0])[sp._var_index] - area[o])) < 1e-10
        assert gmax(np.abs(np.asarray(sp.slope.array[:, 0, 0])[sp._var_index] - slope[o])) < 1e-12
        expr = 2.0 * sp.slope.sym[0] + sp.upstream_area.sym[0]       # an expression containing them
        assert gmax(np.abs(sp._graph_values(expr)[o] - (2.0 * slope[o] + area[o]))) < 1e-9
