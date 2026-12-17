"""Tests of quagmire3.analysis: tree sums, chi / ksn at steady state, basins, sediment budget, I/O.

The steady-state checks use the analytic stream-power solution: with uplift U,
erodibility K, m = 0.5, n = 1, every channel has S = (U/K) A^-0.5, so ksn = U/K,
z is linear in chi for theta_ref = 0.5, and the best concavity is 0.5.
Runs on 1 or several ranks (the network is gathered on every rank).
"""
import os
import sys

import numpy as np
import pytest
import sympy

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import underworld3 as uw  # noqa: E402
from quagmire3 import Quagmire, ErosionDepositionPrecipitation  # noqa: E402
from quagmire3 import analysis  # noqa: E402

U, K = 1.0e-3, 1.0e-5


def _mesh(Lx, Ly, dx, outflow):
    X, Y = np.meshgrid(np.arange(int(round(Lx / dx)) + 1) * dx, np.arange(int(round(Ly / dx)) + 1) * dx)
    x, y = X.ravel(), Y.ravel()
    edge = (x < 1) | (y < 1) | (x > Lx - 1) | (y > Ly - 1)
    rng = np.random.default_rng(1)
    x = x + np.where(edge, 0.0, rng.uniform(-0.2, 0.2, x.size) * dx)
    y = y + np.where(edge, 0.0, rng.uniform(-0.2, 0.2, y.size) * dx)
    return uw.meshing.DelaunayMesh(x, y, on_boundary=outflow(x, y, edge), boundary_name="Outflow")


def _noise(sp):
    xy = np.asarray(sp.topography.coords)
    r = np.mod(np.sin(12.9898 * xy[:, 0] / 500 + 78.233 * xy[:, 1] / 500) * 43758.5453, 1.0)
    return r * sp.mask.array[:, 0, 0]


def _fill(sp):
    for _ in range(50):
        if sp.identify_global_low_points(ref_height=-1.0e300) == 0:
            return
        sp.low_points_swamp_fill(ref_height=-1.0e300)


@pytest.fixture(scope="module")
def steady():
    """A 20 x 15 km block at steady state between uplift and stream power."""
    mesh = _mesh(20.0e3, 15.0e3, 500.0, lambda x, y, edge: edge)
    sp = Quagmire(mesh, downhill_neighbours=1)
    sp.set_topography(_noise(sp))
    _fill(sp)
    ed = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=0.5, n=1.0, d=0.0, erodibility=K,
                                        uplift=U * sp.mask.sym[0])
    while ed.time < 2.0e6:
        ed.solve(timestep=0.5 * ed.estimate_dt())
        _fill(sp)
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
    path = str(tmp_path_factory.mktemp("qx")) if uw.mpi.rank == 0 else None
    path = uw.mpi.comm.bcast(path)
    mesh = _mesh(16.0e3, 8.0e3, 500.0, lambda x, y, edge: x > 16.0e3 - 1.0)
    sp = Quagmire(mesh, downhill_neighbours=1)
    x, _ = mesh.X
    uplift = 0.5e-3 * (1 - sympy.tanh((x - 8.0e3) / 1.0e3)) * sp.mask.sym[0]
    sp.set_topography(_noise(sp) + 1.0e-3 * (16.0e3 - np.asarray(sp.topography.coords)[:, 0])
                      * sp.mask.array[:, 0, 0])
    _fill(sp)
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
