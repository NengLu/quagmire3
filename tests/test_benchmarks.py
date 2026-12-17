"""Fast versions of examples/Benchmarks (analytic baselines for the quagmire3 options added there).

* ``neighbour_rule="slope"`` routes a plane straight downslope;
* ``sp.downstream_slope()`` equals the analytic slope of a plane along the routing;
* swamp fill of a breached crater gives the analytic lake level 0.6 (B2);
* Yuan et al. (2019) deposition gives D/E = G/(1+G) exactly (B4e);
* ``sp.diffuse`` keeps BDF2 (``order=2``) second order in time (B4b);
* stream power with ``slope="downstream"`` reaches the kinematic-wave solution (B4c).

Run with ``pytest tests/`` (serial) or ``mpiexec -n 2 pytest tests/``.
"""

import os
import sys

import numpy as np
import pytest

import underworld3 as uw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples", "Benchmarks"))
from benchmark_utils import hex_points, make_surface, gather  # noqa: E402  (also puts quagmire3 on the path)
from quagmire3 import ErosionDepositionPrecipitation  # noqa: E402

pytestmark = pytest.mark.level_1


def _max(value):
    from mpi4py import MPI
    return uw.mpi.comm.allreduce(float(value), op=MPI.MAX) if uw.mpi.size > 1 else float(value)


def test_steepest_rule_and_downstream_slope_on_plane():
    x, y = hex_points(1.0, 0.5, 0.05)
    sp = make_surface(x, y, x < 1e-9, lambda x, y: 0.1 * x, downhill_neighbours=1, neighbour_rule="slope")
    owned = sp._owned[np.asarray(sp.bmask)[sp._owned]]    # owned interior nodes (indices)
    down = sp.down_neighbour[1]
    # every interior receiver is the neighbour straight downslope (same row, dx closer to x = 0)
    assert _max(np.max(np.abs(sp.coords[down][owned, 1] - sp.coords[owned, 1]))) < 1e-9
    S = sp.downstream_slope()
    assert _max(np.max(np.abs(S[owned] - 0.1))) < 1e-9


def test_swamp_fill_crater_level():
    x, y = hex_points(2.0, 2.0, 0.02)
    x, y = x - 1.0, y - 1.0

    def crater(x, y):
        r, theta = np.hypot(x, y), np.arctan2(y, x)
        return np.exp(-((r - 0.5) ** 2) / 0.04) * (1.0 - 0.4 * np.exp(-theta**2 / 0.09))

    edge = (np.abs(x) > 1 - 1e-9) | (np.abs(y) > 1 - 1e-9)
    sp = make_surface(x, y, edge, crater)
    h0 = sp._graph_values(sp.topography).copy()
    for _ in range(50):
        if sp.identify_global_low_points(ref_height=-1e300) == 0:
            break
        sp.low_points_swamp_fill(ref_height=-1e300)
    assert sp.identify_global_low_points(ref_height=-1e300) == 0
    c, h, h_orig = gather(sp, sp.topography, h0)
    if uw.mpi.rank == 0:
        level = h[h - h_orig > 1e-9].max()
        assert abs(level - 0.6) < 2e-2


@pytest.mark.parametrize("G", [0.5, 2.0])
def test_yuan_deposition_ratio(G):
    x, y = hex_points(1.0, 1.0, 0.05, jitter=0.5)
    sp = make_surface(x, y, x < 1e-9, lambda x, y: 0.1 * x, downhill_neighbours=2)
    ed = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=0.0, n=1.0, d=0.0, erodibility=1e-3, G=G,
                                        slope="nodal")   # exact P1 gradient: uniform E on the plane
    E, D = ed.update_rates()
    interior = sp._owned[np.asarray(sp.bmask)[sp._owned]]
    assert _max(np.max(np.abs(D[interior] / E[interior] - G / (1 + G)), initial=0.0)) < 1e-10


def test_diffuse_keeps_bdf2_order():
    kappa = 0.01
    t_end = 1.0 / (2.0 * np.pi**2 * kappa)

    def error(nsteps):
        x, y = hex_points(1.0, 1.0, 0.05)
        edge = (x < 1e-9) | (x > 1 - 1e-9) | (y < 1e-9) | (y > 1 - 1e-9)
        sp = make_surface(x, y, edge, lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y))
        hill = uw.systems.Diffusion(sp.mesh, sp.topography, order=2)
        hill.constitutive_model = uw.constitutive_models.DiffusionModel
        hill.constitutive_model.Parameters.diffusivity = kappa
        hill.add_dirichlet_bc(0.0, "All_Boundaries")
        hill.tolerance = 1e-10
        for _ in range(nsteps):
            sp.diffuse(hill, t_end / nsteps)
        c, h = gather(sp, sp.topography)
        exact = np.exp(-1.0) * np.sin(np.pi * c[:, 0]) * np.sin(np.pi * c[:, 1])
        return np.max(np.abs(h - exact)) if uw.mpi.rank == 0 else 0.0

    e4, e8 = error(4), error(8)
    if uw.mpi.rank == 0:
        assert np.log2(e4 / e8) > 1.7


def test_kinematic_wave_downstream_slope():
    U, K, dx = 1e-3, 0.5, 0.04
    x, y = hex_points(1.0, 0.5, dx)
    sp = make_surface(x, y, x < 1e-9, lambda x, y: 0.0 * x, downhill_neighbours=1, neighbour_rule="slope")
    ed = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=0.0, n=1.0, d=0.0, erodibility=K,
                                        uplift=U * sp.mask.sym[0], slope="downstream")
    n = int(np.ceil(1.0 / (0.4 * dx / K)))
    ed.solve(timestep=1.0 / n, steps=n)
    c, h = gather(sp, sp.topography)
    if uw.mpi.rank == 0:
        exact = U * np.minimum(1.0, c[:, 0] / K)
        assert np.all(np.isfinite(h))
        assert np.mean(np.abs(h - exact)) / U < 0.03


def test_slope_option_validated():
    x, y = hex_points(1.0, 0.5, 0.1)
    sp = make_surface(x, y, x < 1e-9, lambda x, y: 0.1 * x)
    with pytest.raises(ValueError):
        ErosionDepositionPrecipitation(sp, precipitation=1.0, slope="centred")


@pytest.mark.parametrize("N", [1, 3])
def test_drainage_fractions_partition_the_water(N):
    """On a cone draining to the rim, the fractions through complementary rim halves add up to 1 everywhere."""
    from benchmark_utils import disc_points, drainage_fraction
    x, y = disc_points(1.0, 0.05, jitter=0.5)
    sp = make_surface(x, y, np.hypot(x, y) > 1 - 1e-9, lambda x, y: 1.0 - np.hypot(x, y), downhill_neighbours=N)
    rim = np.hypot(sp.coords[:, 0], sp.coords[:, 1]) > 1 - 1e-9
    east = sp.coords[:, 0] > 0
    f_east = drainage_fraction(sp, rim & east, rim)
    f_west = drainage_fraction(sp, rim & ~east, rim)
    owned = sp._owned
    assert _max(np.max(np.abs(f_east[owned] + f_west[owned] - 1.0))) < 1e-9
    if N == 1:   # single receiver: an ordinary catchment, 0 or 1
        assert _max(np.max(np.minimum(f_east[owned], 1.0 - f_east[owned]))) < 1e-12


def test_slope_type_defaults_and_steepest_downstream_slope():
    """Defaults are the slope-type rules; the steepest downstream slope does not depend on N."""
    from quagmire3 import Quagmire
    import inspect
    defaults = inspect.signature(Quagmire.__init__).parameters
    assert defaults["neighbour_rule"].default == "slope"
    assert defaults["flow_solver"].default == "ksp"
    x, y = hex_points(1.0, 0.5, 0.05)
    s1 = make_surface(x, y, x < 1e-9, lambda x, y: 0.1 * x, downhill_neighbours=1, neighbour_rule="slope")
    s3 = make_surface(x, y, x < 1e-9, lambda x, y: 0.1 * x, downhill_neighbours=3, neighbour_rule="slope")
    ed = ErosionDepositionPrecipitation(s3, precipitation=1.0)
    assert ed.slope == "downstream"
    inner = s1._owned[np.asarray(s1.bmask)[s1._owned]]
    steep1, steep3 = s1.downstream_slope(), s3.downstream_slope()
    assert _max(np.max(np.abs(steep1[inner] - steep3[inner]))) < 1e-12      # same nodes on every rank
    assert _max(np.max(np.abs(steep3[inner] - 0.1))) < 1e-9                  # regular lattice: edge along x
    weighted = s3.downstream_slope(kind="weighted")
    assert _max(np.max(weighted[inner] - steep3[inner])) <= 1e-12          # a weighted mean is never steeper
    with pytest.raises(ValueError):
        s3.downstream_slope(kind="mean")


@pytest.mark.parametrize("N", [1, 3])
def test_ksp_flow_solver_matches_cascade(N):
    """The IDA-style KSP solve and Quagmire's cascade give the same upstream integrals."""
    from benchmark_utils import disc_points
    x, y = disc_points(1.0, 0.04, jitter=0.5)
    sp = make_surface(x, y, np.hypot(x, y) > 1 - 1e-9,
                      lambda x, y: 1.0 - np.hypot(x, y) + 0.02 * np.sin(9 * x) * np.cos(7 * y),
                      downhill_neighbours=N)
    v = np.asarray(sp.area) * (1.0 + np.asarray(sp.coords)[:, 0] ** 2)
    owned = sp._owned
    for uphill in (False, True):
        a, its = sp.cumulative_flow(v, uphill=uphill, return_iterations=True, method="ksp", warm_start="t")
        b, hops = sp.cumulative_flow(v, uphill=uphill, return_iterations=True, method="cascade")
        assert _max(np.max(np.abs(a[owned] - b[owned]))) < 1e-7 * _max(np.max(np.abs(b[owned])))
        assert its < hops
    # warm start from the exact answer: converged without iterating
    _, its = sp.cumulative_flow(v, return_iterations=True, warm_start="t")
    assert its == 0
    assert sp.flow_stats["fallbacks"] == 0
