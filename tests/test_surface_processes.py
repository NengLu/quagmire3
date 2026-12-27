"""4. Surface-process equations (``quagmire3.systems``).

Fluvial (``systems.fluvial``):

* ``ErosionDeposition`` and ``ErosionDepositionPrecipitation`` give the stream-power law
  :math:`\\epsilon (PA)^m S^n` computed by hand (downstream and nodal slope);
* :math:`P^d` scales erosion by :math:`P^d`, and a wet season of fraction :math:`f` by :math:`f^{1-d-m}`;
* Yuan et al. (2019) deposition conserves sediment and gives :math:`D/E = G/(1+G)` on a plane;
* time stepping: uplift alone raises the interior by :math:`U\\,\\Delta t`, and stream power with the
  downstream slope reaches the kinematic-wave solution.

Hillslope (``systems.hillslope``):

* ``HillslopeDiffusion`` is the same creep as a hand-built ``uw.systems.Diffusion`` stepped with
  ``sp.diffuse``, conserves volume with closed boundaries, and has the nonlinear and threshold laws;
* ``sp.diffuse`` keeps external changes between solves and keeps BDF2 second order.
"""

import numpy as np
import pytest
import sympy
import underworld3 as uw

from quagmire3 import Quagmire, ErosionDeposition, ErosionDepositionPrecipitation, HillslopeDiffusion
from _helpers import gsum, gmax, hex_points, point_surface, gather, volume

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]


@pytest.fixture(scope="module")
def dome():
    mesh = uw.meshing.Annulus(radiusOuter=3.0, radiusInner=0.0, cellSize=0.15)
    sp = Quagmire(mesh, downhill_neighbours=2)
    x, y = mesh.X
    sp.set_topography(sympy.exp(-0.2 * (x**2 + y**2)))
    return sp


# ------------------------------------------------------------------ fluvial

@pytest.mark.parametrize("slope", ["downstream", "nodal"])
def test_erosion_is_stream_power_by_hand(dome, slope):
    ed = ErosionDepositionPrecipitation(dome, precipitation=2.0, m=0.5, n=1.0, d=0.0, erodibility=0.3,
                                        slope=slope)
    erosion, _ = ed.update_rates()
    A = dome._graph_values(dome.upstream_area)
    S = dome.downstream_slope() if slope == "downstream" else dome._graph_values(dome.slope)
    M = dome._graph_values(dome.mask)
    o = dome._owned
    assert np.allclose(erosion[o], (0.3 * (2.0 * A) ** 0.5 * S * M)[o], rtol=1e-10, atol=1e-14)
    assert ed.slope_values() is not None


def test_quagmire_and_precipitation_laws_agree(dome):
    """ErosionDeposition (rainfall) and ErosionDepositionPrecipitation (P, d = 0) give the same erosion."""
    ed = ErosionDeposition(dome, rainfall=1.5, m=0.5, n=1.0, efficiency=0.2)
    edp = ErosionDepositionPrecipitation(dome, precipitation=1.5, m=0.5, n=1.0, d=0.0, erodibility=0.2)
    e1, _ = ed.update_rates()
    e2, _ = edp.update_rates()
    o = dome._owned
    assert np.allclose(np.asarray(e1)[o], np.asarray(e2)[o], rtol=1e-10, atol=1e-14)
    assert ed.estimate_dt() > 0 and edp.estimate_dt() > 0


def test_precipitation_exponent_and_seasons(dome):
    ed = ErosionDepositionPrecipitation(dome, precipitation=2.0, m=0.5, n=1.0, d=0.0, erodibility=1.0)
    e0 = np.array(ed.update_rates()[0])
    ed.d = 0.42
    assert np.allclose(np.array(ed.update_rates()[0]), 2.0 ** 0.42 * e0, rtol=1e-12, atol=1e-15)

    f, d, m = 0.25, 0.42, 0.5
    ed = ErosionDepositionPrecipitation(dome, precipitation=1.0, m=m, n=1.0, d=d, erodibility=1.0)
    even = np.array(ed.update_rates()[0])
    ed.precipitation = [(1.0 / f, f), (0.0, 1.0 - f)]
    assert np.allclose(np.array(ed.update_rates()[0]), f ** (1.0 - d - m) * even, rtol=1e-10, atol=1e-15)
    ed.precipitation = [(1.0, 0.5), (1.0, 0.4)]
    with pytest.raises(ValueError):
        ed.update_rates()                                   # season fractions must add up to 1


@pytest.mark.parametrize("G", [0.5, 2.0])
def test_deposition_conserves_sediment(dome, G):
    x, y = dome.mesh.X
    ed = ErosionDepositionPrecipitation(dome, precipitation=1.0 + 0.5 * x, m=0.5, n=1.0, d=0.42,
                                        erodibility=1.0, G=G)
    erosion, deposition = ed.update_rates()
    o = dome._owned
    eroded, deposited = gsum((erosion * dome.area)[o]), gsum((deposition * dome.area)[o])
    assert deposited > 0.0
    assert eroded == pytest.approx(deposited + ed.sediment_to_outflow(), rel=1e-6)


@pytest.mark.parametrize("sign", [-1, 1])
def test_sediment_to_outflow_with_a_moving_coast(sign):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 0.5), cellSize=0.03)
    sp = Quagmire(mesh, downhill_neighbours=2, outflow_boundaries=[], base_level=0.0)
    x, y = mesh.X
    sp.set_topography(0.2 * x - 0.06 + 0.003 * sympy.sin(13 * y) * sympy.sin(7 * x))
    ed = ErosionDepositionPrecipitation(sp, precipitation=1.0, d=0.0, erodibility=0.05, G=1.0)
    dt = 0.5 * ed.estimate_dt()
    ed.uplift = sign * 0.004 / dt                  # move the coast by about two thirds of a cell
    ed.solve(timestep=dt)

    # With no inland pits, everything removed at the midpoint must reach the sea.
    net = sp._graph_values(ed.erosion_rate) - sp._graph_values(ed.deposition_rate)
    removed = gsum((sp.area * net)[sp._owned])
    assert ed.sediment_to_outflow() == pytest.approx(removed, rel=1e-6)


@pytest.mark.parametrize("G", [0.5, 2.0])
def test_yuan_deposition_ratio_on_a_plane(G):
    x, y = hex_points(1.0, 1.0, 0.05, jitter=0.5)
    sp = point_surface(x, y, x < 1e-9, lambda x, y: 0.1 * x, downhill_neighbours=2)
    ed = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=0.0, n=1.0, d=0.0, erodibility=1e-3, G=G,
                                        slope="nodal")      # exact P1 gradient: uniform E on the plane
    E, D = ed.update_rates()
    inner = sp._owned[np.asarray(sp.bmask)[sp._owned]]
    assert gmax(np.abs(D[inner] / E[inner] - G / (1 + G))) < 1e-10


def test_options_are_checked(dome):
    with pytest.raises(ValueError):
        ErosionDepositionPrecipitation(dome, precipitation=1.0, slope="centred")
    assert ErosionDepositionPrecipitation(dome, precipitation=1.0).slope == "downstream"     # the default


def test_uplift_alone_raises_the_interior():
    x, y = hex_points(1.0, 0.5, 0.05)
    sp = point_surface(x, y, x < 1e-9, lambda x, y: 0.1 * x, downhill_neighbours=1)
    U, dt = 1.0e-3, 50.0
    ed = ErosionDepositionPrecipitation(sp, precipitation=1.0, erodibility=0.0, uplift=U * sp.mask.sym[0])
    h0 = sp._graph_values(sp.topography).copy()
    ed.solve(timestep=dt, steps=2)
    dh = sp._graph_values(sp.topography) - h0
    o = sp._owned
    inner = np.asarray(sp.bmask)[o]
    assert np.allclose(dh[o][inner], 2 * U * dt) and np.allclose(dh[o][~inner], 0.0)
    assert ed.time == pytest.approx(2 * dt)


def test_kinematic_wave_with_the_downstream_slope():
    """dh/dt = U - K S on a 1-D slope: the steady profile h = U min(1, x/K)."""
    U, K, dx = 1e-3, 0.5, 0.04
    x, y = hex_points(1.0, 0.5, dx)
    sp = point_surface(x, y, x < 1e-9, lambda x, y: 0.0 * x, downhill_neighbours=1)
    ed = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=0.0, n=1.0, d=0.0, erodibility=K,
                                        uplift=U * sp.mask.sym[0], slope="downstream")
    n = int(np.ceil(1.0 / (0.4 * dx / K)))
    ed.solve(timestep=1.0 / n, steps=n)
    c, h = gather(sp, sp.topography)
    exact = U * np.minimum(1.0, c[:, 0] / K)
    assert np.all(np.isfinite(h))
    assert np.mean(np.abs(h - exact)) / U < 0.03


# ------------------------------------------------------------------ hillslope

def _bump():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=0.05)
    sp = Quagmire(mesh, downhill_neighbours=1)
    x, y = mesh.X
    sp.set_topography(sympy.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.02))
    return sp


def test_hillslope_diffusion_is_a_diffusion_solver():
    sp_a, sp_b = _bump(), _bump()
    hill = HillslopeDiffusion(sp_a, diffusivity=1.0e-2)
    manual = uw.systems.Diffusion(sp_b.mesh, sp_b.topography, theta=0.5)
    manual.constitutive_model = uw.constitutive_models.DiffusionModel
    manual.constitutive_model.Parameters.diffusivity = 1.0e-2
    # HillslopeDiffusion defaults to 1e-8; underworld3's own default (1e-4) lets the volume drift
    # ~1e-6 by an amount that depends on the partition (examples/3_Benchmarks_Numerical/N3, N4)
    assert hill.solver.tolerance == pytest.approx(1.0e-8)
    manual.tolerance = hill.solver.tolerance
    v0 = volume(sp_a)
    dt = hill.estimate_dt()
    for _ in range(5):
        hill.solve(timestep=dt)
        sp_b.diffuse(manual, dt)
    a = np.asarray(sp_a.topography.array[:, 0, 0])
    assert np.allclose(a, np.asarray(sp_b.topography.array[:, 0, 0]), atol=1e-10)
    assert gmax(a) < 0.99                                     # the bump spreads ...
    assert volume(sp_a) == pytest.approx(v0, rel=1e-9)       # ... and keeps its volume (closed boundaries)
    assert np.allclose(hill.diffusivity(), 1.0e-2)


@pytest.mark.parametrize("law", ["nonlinear", "threshold"])
def test_slope_dependent_hillslope_laws(law):
    sp = _bump()
    hill = HillslopeDiffusion(sp, diffusivity=1.0e-3, law=law, critical_slope=2.0, kappa_1=1.0e-1, width=0.5)
    kappa = hill.diffusivity()
    S = np.asarray(sp.slope.array[:, 0, 0])
    if law == "nonlinear":
        expected = 1.0e-3 / (1 - np.minimum((S / 2.0) ** 2, 0.99))
    else:
        expected = 1.0e-3 + 0.05 * (1 + np.tanh((S - 2.0) / 0.5))
    assert np.allclose(kappa, expected, rtol=1e-12)
    linear = _bump()
    HillslopeDiffusion(linear, diffusivity=1.0e-3).solve(timestep=1.0)
    v0 = volume(sp)
    hill.solve(timestep=1.0)
    assert volume(sp) == pytest.approx(v0, rel=1e-5)
    assert gmax(sp.topography.array[:, 0, 0]) < gmax(linear.topography.array[:, 0, 0]) - 1e-3   # faster on steep slopes
    hill.kappa_0.sym = 2.0e-3                                 # parameters are uw.expressions
    assert hill.diffusivity().min() > kappa.min()
    with pytest.raises(ValueError):
        HillslopeDiffusion(sp, law="quadratic")


def test_diffuse_keeps_external_changes():
    """A change made between solves (erosion) survives the next solve."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=0.1)
    sp = Quagmire(mesh)
    x, y = mesh.X
    sp.set_topography(1.0 + x)
    hill = HillslopeDiffusion(sp, diffusivity=1.0e-12)
    hill.solve(timestep=1.0)
    before = np.array(sp.topography.array[:, 0, 0])
    sp.set_topography(before - 0.5)
    hill.solve(timestep=1.0)
    assert np.allclose(sp.topography.array[:, 0, 0], before - 0.5, atol=1e-6)


def test_diffuse_keeps_bdf2_second_order():
    kappa = 0.01
    t_end = 1.0 / (2.0 * np.pi**2 * kappa)

    def error(nsteps):
        x, y = hex_points(1.0, 1.0, 0.05)
        edge = (x < 1e-9) | (x > 1 - 1e-9) | (y < 1e-9) | (y > 1 - 1e-9)
        sp = point_surface(x, y, edge, lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y))
        hill = HillslopeDiffusion(sp, diffusivity=kappa, order=2)
        hill.add_dirichlet_bc(0.0, "All_Boundaries")
        hill.solver.tolerance = 1e-10
        for _ in range(nsteps):
            hill.solve(timestep=t_end / nsteps)
        c, h = gather(sp, sp.topography)
        exact = np.exp(-1.0) * np.sin(np.pi * c[:, 0]) * np.sin(np.pi * c[:, 1])
        return np.max(np.abs(h - exact))

    assert np.log2(error(4) / error(8)) > 1.7
