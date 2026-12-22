"""5. Analysis and figures (``quagmire3.analysis``, ``quagmire3.vis``).

The steady-state checks use the analytic stream-power solution: with uplift U,
erodibility K, m = 0.5, n = 1, every channel has S = (U/K) A^-0.5, so ksn = U/K,
z is linear in chi for theta_ref = 0.5, and the best concavity is 0.5.

* tree sums (pointer jumping) against a walk down the receivers; cycles are flagged;
* ``RiverNetwork``: chi, ksn (slope-area and regression), the trunk, theta sensitivity, slope-area fit,
  the network's structure, and ``theta_ref`` as a ``uw.expression``;
* ``Basins``: areas add up to the surface, hypsometry, mean ksn;
* ``write_output`` / ``ModelOutput`` and ``SedimentBudget``: the saved run reads back, and the
  sediment budget closes;
* ``LEMRun``: the LEM output of a coupled run (underworld3's ``.lem`` files, here from a NumPy LEM
  on rank 0) reads back onto a Quagmire, in a box and on a sphere: the heights and the base level
  round-trip, and the steady surface gives ksn = U/K again;
* the figures of ``quagmire3.vis`` draw (serial, Agg backend).

Runs on 1 or several ranks (the network is gathered on every rank).
"""
import numpy as np
import pytest
import sympy
import underworld3 as uw

from quagmire3 import DelaunayMesh, Quagmire, ErosionDepositionPrecipitation
from quagmire3 import analysis, vis
from _helpers import gather, noise, fill_pits, shared_path

pytestmark = pytest.mark.level_1

U, K = 1.0e-3, 1.0e-5


def _mesh(Lx, Ly, dx, outflow):
    X, Y = np.meshgrid(np.arange(int(round(Lx / dx)) + 1) * dx, np.arange(int(round(Ly / dx)) + 1) * dx)
    x, y = X.ravel(), Y.ravel()
    edge = (x < 1) | (y < 1) | (x > Lx - 1) | (y > Ly - 1)
    rng = np.random.default_rng(1)
    x = x + np.where(edge, 0.0, rng.uniform(-0.2, 0.2, x.size) * dx)
    y = y + np.where(edge, 0.0, rng.uniform(-0.2, 0.2, y.size) * dx)
    return DelaunayMesh(x, y, on_boundary=outflow(x, y, edge), boundary_name="Outflow")


@pytest.fixture(scope="module")
def steady():
    """A 20 x 15 km block at steady state between uplift and stream power."""
    mesh = _mesh(20.0e3, 15.0e3, 500.0, lambda x, y, edge: edge)
    sp = Quagmire(mesh, downhill_neighbours=1)
    sp.set_topography(noise(sp))
    fill_pits(sp)
    ed = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=0.5, n=1.0, d=0.0, erodibility=K,
                                        uplift=U * sp.mask.sym[0])
    while ed.time < 2.0e6:
        ed.solve(timestep=0.5 * ed.estimate_dt())
        fill_pits(sp)
    return sp, ed


# ------------------------------------------------------------------ tree sums

def test_tree_integral_matches_walk():
    rng = np.random.default_rng(3)
    n = 500
    receiver = np.arange(n)
    for i in range(1, n):                      # a random tree, every node drains to a smaller index
        receiver[i] = rng.integers(0, i)
    receiver[rng.choice(n, 5, replace=False)] = -1
    receiver = np.where(receiver < 0, np.arange(n), receiver)
    inc = rng.random(n)
    expected = np.empty(n)
    for i in range(n):
        total, j = inc[i], i
        while receiver[j] != j:
            j = receiver[j]
            total += inc[j]
        expected[i] = total
    assert np.allclose(analysis.tree_integral(receiver, inc), expected)
    root = analysis.tree_root(receiver)
    assert np.all(receiver[root] == root)


def test_tree_root_flags_cycles():
    receiver = np.array([0, 2, 1, 1])          # 1 <-> 2 is a cycle, 3 drains into it
    root = analysis.tree_root(receiver)
    assert root[0] == 0 and np.all(root[1:] == -1)


# ------------------------------------------------------------------ network

def test_steady_state_ksn_and_chi(steady):
    sp, _ = steady
    net = analysis.RiverNetwork(sp, area_threshold=1.0e6, theta_ref=0.5)
    ch = net.is_channel & ~net.outflow
    assert ch.sum() > 50
    # slope-area ksn: exact at steady state
    assert np.median(np.abs(net.ksn_local_values[ch] / (U / K) - 1)) < 1e-6
    # regression ksn (dz/dchi): the same away from the network's ends
    assert abs(np.nanmedian(net.ksn_values[ch]) / (U / K) - 1) < 1e-3
    # z linear in chi along the trunk, slope ks
    trunk = net.trunk()
    ksn, r2 = trunk.fit_ksn()
    assert abs(ksn / (U / K) - 1) < 5e-3 and r2 > 0.9999
    # best concavity = m / n
    thetas, r2s, best = net.theta_sensitivity(np.arange(0.3, 0.71, 0.05), basin=0)
    assert abs(best - 0.5) < 1e-9 and r2s.max() > 0.9999
    sa = net.slope_area()
    assert abs(sa["theta"] - 0.5) < 0.01 and abs(sa["ks"] / (U / K) - 1) < 0.02


def test_network_structure(steady):
    sp, _ = steady
    net = analysis.RiverNetwork(sp, area_threshold=1.0e6, theta_ref=0.5)
    n = net.receiver.size
    nodes = np.arange(n)
    # outflow nodes are sinks, and every node drains to an outflow node (no pits after filling)
    assert np.all(net.receiver[net.outflow] == nodes[net.outflow])
    assert np.all(net.outflow[net.root])
    # chi and flow distance increase upstream; L(outlet) = 0
    up = net.receiver != nodes
    assert np.all(net.chi_values[up] > net.chi_values[net.receiver[up]])
    assert np.all(net.L[net.outflow] == 0)
    # Strahler order: heads are 1, order never decreases downstream on the channels
    assert np.all(net.order[net.heads()] == 1)
    c = net.is_channel & up
    assert np.all(net.order[net.receiver[c]] >= net.order[c])
    # streams of a basin start with the trunk and cover its channel nodes
    streams = net.streams(basin=0)
    assert streams[0].length == pytest.approx(net.trunk(0).length)
    covered = np.unique(np.concatenate([s.nodes for s in streams]))
    assert set(net.channel_nodes(0)) <= set(covered)
    # the MeshVariables carry the arrays
    assert np.allclose(np.nan_to_num(net.nodal(net.chi_values))[sp._var_index], net.chi.array[sp._var_index, 0, 0])


def test_theta_ref_expression(steady):
    sp, _ = steady
    net = analysis.RiverNetwork(sp, area_threshold=1.0e6, theta_ref=0.5)
    chi_05 = net.chi_values.copy()
    net.theta_ref.sym = 0.4
    net.update()
    assert not np.allclose(chi_05, net.chi_values)
    assert np.allclose(net.chi_for(0.5), chi_05)
    assert np.allclose(net.chi_for(0.4), net.chi_values)


def test_basins(steady):
    sp, _ = steady
    net = analysis.RiverNetwork(sp, area_threshold=1.0e6, theta_ref=0.5)
    basins = analysis.Basins(net, min_area=0.0)
    # every node is in one basin: the areas add up to the surface
    assert basins.table["area"].sum() == pytest.approx(net.nodal_area.sum())
    assert np.all(np.diff(basins.table["area"]) <= 0)                       # numbered by size
    big = analysis.Basins(net, largest=3)
    assert np.all((big.table["hypsometric_integral"] > 0) & (big.table["hypsometric_integral"] < 1))
    assert np.allclose(big.table["mean_ksn"], U / K, rtol=0.02)
    area, height, hi = big.hypsometry(0)
    assert area[0] == pytest.approx(1.0) and area[-1] == pytest.approx(0.0, abs=1e-12)
    assert hi == pytest.approx(big.table["hypsometric_integral"][0])


def test_hypsometric_curve_of_uniform_heights():
    z = np.linspace(0.0, 1.0, 100001)
    area, height, hi = analysis.hypsometric_curve(z)
    assert hi == pytest.approx(0.5, abs=1e-6)
    assert np.allclose(area, 1.0 - height, atol=1e-4)


# ------------------------------------------------------------------ sediment and I/O

def test_sediment_budget_and_output(tmp_path_factory):
    """A range eroding into a basin with deposition (G = 1): rates close the mass balance,
    and the volumes from the topography match the time-integrated rates."""
    path = shared_path(tmp_path_factory.mktemp("qx"))
    mesh = _mesh(16.0e3, 8.0e3, 500.0, lambda x, y, edge: x > 16.0e3 - 1.0)
    sp = Quagmire(mesh, downhill_neighbours=1)
    x, _ = mesh.X
    uplift = 0.5e-3 * (1 - sympy.tanh((x - 8.0e3) / 1.0e3)) * sp.mask.sym[0]
    sp.set_topography(noise(sp) + 1.0e-3 * (16.0e3 - np.asarray(sp.topography.coords)[:, 0])
                      * sp.mask.array[:, 0, 0])
    fill_pits(sp)
    ed = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=0.5, n=1.0, d=0.0, erodibility=K, G=1.0,
                                        uplift=uplift)
    fields = [ed.erosion_rate, ed.deposition_rate]
    ed.update_rates()
    analysis.write_output(sp, "fore", 0, time=0.0, fields=fields, outputPath=path)
    for k in range(1, 9):
        while ed.time < k * 0.05e6 - 1.0:
            ed.solve(timestep=min(0.25 * ed.estimate_dt(), k * 0.05e6 - ed.time))
        ed.update_rates()
        analysis.write_output(sp, "fore", k, time=ed.time, fields=fields, outputPath=path)
    h_end = np.sort(analysis.network._Gather(sp).to_global(sp._graph_values(sp.topography)))

    out = analysis.ModelOutput("fore", outputPath=path, downhill_neighbours=1)
    assert out.steps == list(range(9)) and set(out.fields) == {"h", "E_P", "D_P"}
    assert out.time(8) == pytest.approx(0.4e6)
    sp2 = out.load(8)
    assert np.allclose(np.sort(analysis.network._Gather(sp2).to_global(sp2._graph_values(sp2.topography))), h_end)
    coords, values = out.read_raw("h", 8)
    assert values.shape[0] == coords.shape[0]

    x2, _ = out.mesh.X
    budget = analysis.SedimentBudget(sp2, uplift=0.5e-3 * (1 - sympy.tanh((x2 - 8.0e3) / 1.0e3)) * sp2.mask.sym[0])
    for i in out.steps:
        out.load(i)
        budget.add(out.time(i), erosion_rate=out.read("E_P", i), deposition_rate=out.read("D_P", i))
    rates = budget.rates()
    # mass balance at every step: export = production - deposition
    assert np.allclose(rates["export"], rates["production"] - rates["deposition"], rtol=1e-8)
    assert np.all(rates["export"] > 0)
    # no pits were filled after the start, so the topography gives the same volumes as the rates
    vol, integ = budget.volumes(), budget.integrated_rates()
    net_rates = integ["production"][-1] - integ["deposition"][-1]
    assert vol["exported"][-1] == pytest.approx(net_rates, rel=0.05)
    assert vol["deposited"][-1] > 0
    nodes, flux = budget.outlet_fluxes(top=3)
    assert len(nodes) == 3 and np.all(np.diff(flux) <= 0)
    assert budget.depocentre()["volume"] == pytest.approx(vol["deposited"][-1], rel=1e-12)

    if uw.mpi.size == 1:                                        # the budget figure (serial)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ax = vis.plot_sediment_budget(budget, time_scale=1e-6, volume_scale=1e-9)
        assert len(ax.lines) == 6                               # three volumes from the topography + three from the rates
        plt.close("all")


def _write_lem_output(path, name, points, cells, fixed, h, mesh, geometry="box", radius=None):
    """``<name>.lem.00000.h5`` as underworld3's coupler writes it, from a NumPy LEM on rank 0 that holds ``h``."""
    from underworld3.coupling.lem import LEMCoupler, RootLEM
    from underworld3.coupling.lem.engines import LEMEngine

    class Held(LEMEngine):
        def run(self, dt):
            return {"eroded": 0.0, "deposited": 0.0}

    Held.geometry, Held.radius = geometry, radius
    lem = RootLEM(lambda: Held(points, cells, fixed, h), fixed_boundary=False)
    coupler = LEMCoupler(mesh, lambda p: np.zeros((np.asarray(p).shape[0], 3)), lem)
    coupler.write_timestep(name, 0, outputPath=path)


def test_lem_output_of_a_coupled_run_reads_back_for_analysis(steady, tmp_path_factory):
    from scipy.spatial import Delaunay

    sp, _ = steady
    path = shared_path(tmp_path_factory.mktemp("lem"))
    coords, h, mask = gather(sp, sp.topography, sp.mask)
    outflow = mask < 0.5
    tectonic = uw.meshing.StructuredQuadBox(elementRes=(2, 2, 1), minCoords=(0.0, 0.0, -5.0e3),
                                            maxCoords=(20.0e3, 15.0e3, 5.0e3))
    _write_lem_output(path, "steady", coords, Delaunay(coords).simplices, outflow, h, tectonic)

    run = analysis.LEMRun("steady", outputPath=path, downhill_neighbours=1)
    assert run.indices == [0] and run.geometry == "box"
    sp2 = run.load(0)
    coords2, h2, mask2 = gather(sp2, sp2.topography, sp2.mask)
    assert np.abs(coords2 - coords).max() < 1.0e-9
    assert np.array_equal(h2, h) and np.array_equal(mask2 < 0.5, outflow)
    # values() are at this rank's nodes, ghosts included: count each node once
    _, area = gather(sp2, sp2._graph_values(run.values("node_area", 0)))
    assert area.sum() == pytest.approx(20.0e3 * 15.0e3, rel=1e-12)

    net = analysis.RiverNetwork(sp2, area_threshold=1.0e6, theta_ref=0.5)
    ch = net.is_channel & ~net.outflow
    assert ch.sum() > 50
    assert np.median(np.abs(net.ksn_local_values[ch] / (U / K) - 1)) < 1e-6
    basins = analysis.Basins(net, min_area=0.0)
    assert basins.table["area"].sum() == pytest.approx(20.0e3 * 15.0e3)


def test_lem_output_on_a_sphere_reads_back(tmp_path_factory):
    from underworld3.coupling.lem.engines.geometry import fibonacci_sphere

    path = shared_path(tmp_path_factory.mktemp("lem_sphere"))
    points, cells = fibonacci_sphere(600)
    h = 0.05 * np.exp(-((points[:, 0] - 1.0) ** 2 + points[:, 1] ** 2 + points[:, 2] ** 2) / 0.5**2)
    sea = h < 1.0e-3
    shell = uw.meshing.SphericalShell(radiusOuter=1.2, radiusInner=0.7, cellSize=0.3)
    _write_lem_output(path, "globe", points, cells, sea, h, shell, "sphere", 1.0)

    run = analysis.LEMRun("globe", outputPath=path)
    assert run.geometry == "sphere" and run.radius == 1.0
    sp = run.load(0)
    coords, h2, mask = gather(sp, sp.topography, sp.mask)
    order = np.lexsort(np.round(points, 10).T[::-1])
    assert np.abs(coords - points[order]).max() < 1.0e-12
    assert np.array_equal(h2, h[order]) and np.array_equal(mask < 0.5, sea[order])


def test_lem_output_without_the_base_level_is_refused(tmp_path):
    import h5py

    path = shared_path(tmp_path)
    if uw.mpi.rank == 0:
        with h5py.File(f"{path}/old.lem.00000.h5", "w") as f:
            f.attrs.update({"time": 0.0, "time_units": "model", "backend": "RootLEM"})
            f["geometry/vertices"] = np.zeros((3, 3))
            f["topology/cells"] = np.array([[0, 1, 2]])
            f.create_dataset("fields/elevation", data=np.zeros(3)).attrs["units"] = "model"
    uw.mpi.barrier()
    with pytest.raises(ValueError, match="base_level"):
        analysis.LEMRun("old", outputPath=path)


# ------------------------------------------------------------------ figures

@pytest.mark.skipif(uw.mpi.size > 1, reason="the figures are drawn on one process")
def test_figures_draw(steady):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sp, ed = steady
    net = analysis.RiverNetwork(sp, area_threshold=1.0e6, theta_ref=0.5)
    basins = analysis.Basins(net, largest=4)
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    ax = axes.ravel()
    vis.plot_map(sp, sp.topography, ax=ax[0], scale=1e-3)
    vis.plot_chi_map(net, ax=ax[1], scale=1e-3)
    vis.plot_ksn_map(net, ax=ax[2], scale=1e-3)
    vis.plot_basins(basins, ax=ax[3], scale=1e-3)
    vis.plot_chi_profiles(net, basin=0, ax=ax[4])
    vis.plot_profiles(net.trunk(0), ax=ax[5], colorby="ksn")
    sa = vis.plot_slope_area(net, ax=ax[6])
    thetas, r2, best = net.theta_sensitivity(np.arange(0.3, 0.71, 0.1), basin=0)
    vis.plot_theta_sensitivity(thetas, r2, ax=ax[7])
    vis.plot_hypsometry(basins, ax=ax[8])
    assert abs(sa["theta"] - 0.5) < 0.01
    assert all(a.has_data() for a in ax)
    plt.close(fig)
    fig, axes = vis.plot_fields(sp, {"h": sp.topography, "E": ed.erosion_rate})
    assert np.size(axes) == 2
    plt.close("all")
