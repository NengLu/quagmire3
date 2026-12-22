"""3. Flow routing: the river network that the models run on (``quagmire3.flow``).

Closed-form or conservation baselines:

* on a tilted plane all upstream area leaves through the low edge (1, 2, 3 receivers), and the
  steepest receiver is straight downslope, with the plane's slope as ``downstream_slope``;
* in a bowl all area drains to the single pit;
* upstream integrals are linear, and the integral of 1 is the drainage area;
* the KSP solve, its two block solves and Quagmire's cascade agree, down- and uphill;
* receivers equal a full sort of each node's neighbours (both rules, ties included);
* catchments label every node and add up to the surface;
* swamp filling removes every pit, never lowers the surface, and fills a crater to its spill level;
* least-cost depression routing leaves no pit, sends all area out, and follows the bed of a dammed
  valley where filling cuts straight across it; an outflow mask (a lagoon) is a sink;
* on an exactly flat floor with one outlet, the flat gradients gather the flow along its middle;
* breaching cuts a road embankment where the valley crosses it, within the depth limit given;
* smoothing reproduces constants and uphill smoothing keeps the mean;
* on a sphere with a sea level all area ends in the sea;
* ``upstream_area`` and ``slope`` are never stale after a topography change.
"""

import numpy as np
import pytest
import sympy
import underworld3 as uw

from quagmire3 import Quagmire
from _helpers import gsum, gmax, hex_points, disc_surface, point_surface, gather, fill_pits

pytestmark = pytest.mark.level_1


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
