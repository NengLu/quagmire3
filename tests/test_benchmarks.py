"""Benchmarks of the surface-process equations (``quagmire3.systems``): closed forms and long runs.

* hillslope creep of cos(pi x) cos(pi y) in a closed unit box decays as exp(-2 pi^2 kappa t), and the
  P1 error converges at second order in space (BDF2 in time, its error ~5 % of the space error);
* stream power with n = 0.5 and 2 on a tilted plane is K (PA)^m S^n, with S the slope of the plane and
  A = dy (L - x + dx/2), the strip of a row of a hexagonal lattice upslope of the node;
* on a sphere of radius R the harmonics of degree 1 and 2 decay as exp(-kappa l(l+1) t / R^2);
* on a sphere with a sea level, erosion = deposition + sediment into the sea, and the sea floor does
  not change;
* over 100 steps the sediment budget closes (eroded = deposited + exported, and the volume changes by
  uplift - exported), and creep in a closed box keeps its volume.
"""

import numpy as np
import pytest
import sympy
import underworld3 as uw

from quagmire3 import Quagmire, ErosionDeposition, ErosionDepositionPrecipitation, HillslopeDiffusion
from _helpers import gsum, gmax, hex_points, point_surface, volume

pytestmark = [pytest.mark.level_3, pytest.mark.tier_b]


# ------------------------------------------------------------------ hillslope

def test_hillslope_eigenmode_converges_at_second_order():
    kappa = 0.01
    decay = 2.0 * np.pi**2 * kappa                       # kappa (k^2 + l^2), k = l = pi
    t_end = 0.5 / decay

    def error(cell, nsteps):
        mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=cell,
                                                 regular=True)
        sp = Quagmire(mesh, downhill_neighbours=1)
        x, y = mesh.X
        sp.set_topography(sympy.cos(np.pi * x) * sympy.cos(np.pi * y))
        hill = HillslopeDiffusion(sp, diffusivity=kappa, order=2)     # BDF2 (order=1 is backward Euler)
        hill.solver.tolerance = 1.0e-10
        for _ in range(nsteps):
            hill.solve(timestep=t_end / nsteps)
        o = sp._owned
        c, a = np.asarray(sp.coords)[o], sp.area[o]
        exact = np.exp(-decay * t_end) * np.cos(np.pi * c[:, 0]) * np.cos(np.pi * c[:, 1])
        return np.sqrt(gsum(a * (sp._graph_values(sp.topography)[o] - exact) ** 2) / gsum(a))

    # dt ~ h: the BDF2 error (dt^2) stays ~5 % of the P1 error (h^2) on every mesh (measured)
    errors = np.array([error(0.1, 32), error(0.05, 64), error(0.025, 128)])
    rates = np.log2(errors[:-1] / errors[1:])
    # regular meshes: on gmsh's irregular ones the rate moves by +-0.25 with the cell size
    assert np.all(np.abs(rates - 2.0) < 0.1)


def test_spherical_harmonics_decay_on_a_sphere():
    """Creep of Y1 + Y2 on a sphere of radius 2: each harmonic decays as exp(-kappa l(l+1) t / R^2)."""
    R, kappa = 2.0, 0.04
    mesh = uw.meshing.SphericalManifold(radius=R, cellSize=0.1 * R)
    sp = Quagmire(mesh, downhill_neighbours=1)
    x, y, z = mesh.X
    sp.set_topography(z / R + x * y / R**2)
    hill = HillslopeDiffusion(sp, diffusivity=kappa, order=2)
    hill.solver.tolerance = 1.0e-10
    t_end, nsteps = R**2 / (6.0 * kappa), 32                         # Y2 decays by e
    for _ in range(nsteps):
        hill.solve(timestep=t_end / nsteps)
    o = sp._owned
    c, a, h = np.asarray(sp.coords)[o], sp.area[o], sp._graph_values(sp.topography)[o]
    for l, Y in ((1, c[:, 2] / R), (2, c[:, 0] * c[:, 1] / R**2)):
        amplitude = gsum(a * h * Y) / gsum(a * Y * Y)                # Y1, Y2 orthogonal to 1e-5 on this mesh
        # P1 on the polyhedron: measured errors 7e-4 (l = 1) and 4e-3 (l = 2), O(h^2)
        assert amplitude == pytest.approx(np.exp(-kappa * l * (l + 1) * t_end / R**2), rel=1e-2)


def test_hillslope_volume_is_conserved_over_100_steps():
    """Creep of an off-centre bump in a closed box (no flux through the walls) keeps its volume."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=0.05)
    sp = Quagmire(mesh, downhill_neighbours=1)
    x, y = mesh.X
    sp.set_topography(sympy.exp(-((x - 0.3) ** 2 + (y - 0.6) ** 2) / 0.02))
    hill = HillslopeDiffusion(sp, diffusivity=1.0e-2)
    hill.solver.tolerance = 1.0e-10
    v0, dt, drift = volume(sp), hill.estimate_dt(), 0.0
    for _ in range(100):
        hill.solve(timestep=dt)
        drift = max(drift, abs(volume(sp) / v0 - 1.0))
    assert gmax(sp._graph_values(sp.topography)[sp._owned]) < 0.2     # spread out to the walls
    # each solve's residual (rtol 1e-10) is the only loss of volume; measured 2e-13 after 100 steps
    assert drift < 1e-9


# ------------------------------------------------------------------ fluvial

@pytest.mark.parametrize("slope", ["downstream", "nodal"])
@pytest.mark.parametrize("n", [0.5, 2.0])
def test_stream_power_with_n_on_a_plane(n, slope):
    """E = K (PA)^m S^n on h = s x: S = s, and A = dy (L - x + dx/2), the strip of the node's row from
    x - dx/2 up to the high edge (each node of a hexagonal lattice holds dx dy)."""
    L, W, dx, s, P, K, m = 1.0, 0.5, 0.05, 0.1, 2.0, 1.0e-3, 0.5
    x, y = hex_points(L, W, dx)
    sp = point_surface(x, y, x < 1e-9, lambda x, y: s * x, downhill_neighbours=1)
    dy = W / round(W / (dx * np.sqrt(3.0) / 2.0))                     # the row spacing of hex_points
    c = np.asarray(sp.coords)[sp._owned]
    # rows on the long edges hold half strips; the first and last nodes of a row are off the lattice
    inner = (c[:, 1] > 1e-9) & (c[:, 1] < W - 1e-9) & (c[:, 0] > 1.2 * dx) & (c[:, 0] < L - 1e-9)
    expected = K * (P * dy * (L - c[inner, 0] + 0.5 * dx)) ** m * s ** n
    for ed in (ErosionDeposition(sp, rainfall=P, m=m, n=n, efficiency=K, slope=slope),
               ErosionDepositionPrecipitation(sp, precipitation=P, m=m, n=n, d=0.0, erodibility=K, slope=slope)):
        erosion = np.asarray(ed.update_rates()[0])[sp._owned]
        assert gmax(np.abs(erosion[inner] / expected - 1.0)) < 1e-9     # A is a KSP solve to rtol 1e-12


def test_sediment_budget_on_a_sphere_with_a_sea():
    """Land around (1, 0, 0), sea below 0: erosion = deposition + sediment into the sea, and the sea
    floor does not change (sediment leaves)."""
    mesh = uw.meshing.SphericalManifold(radius=1.0, cellSize=0.1)
    sp = Quagmire(mesh, downhill_neighbours=2, base_level=0.0)
    x, y, z = mesh.X
    sp.set_topography(0.1 * sympy.exp(-((x - 1.0) ** 2 + y**2 + z**2) / 0.5) - 0.02)
    ed = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=0.5, n=1.0, d=0.0, erodibility=0.05, G=1.0)
    o, a = sp._owned, sp.area[sp._owned]

    def balance():
        # rates and sea of one state: after solve() the flux is the midpoint's but the coast has moved
        erosion, deposition = ed.update_rates()
        return gsum(a * erosion[o]), gsum(a * deposition[o]), ed.sediment_to_outflow()

    eroded, deposited, to_sea = balance()
    assert deposited > 0.1 * eroded and to_sea > 0.1 * eroded
    # routing weights sum to 1 and there are no pits: closes to round-off (measured 1e-16)
    assert eroded == pytest.approx(deposited + to_sea, rel=1e-9)
    for _ in range(10):
        dt = 0.5 * ed.estimate_dt()
        h0 = sp._graph_values(sp.topography)[o]
        ed.solve(timestep=dt)
        dh = sp._graph_values(sp.topography)[o] - h0
        net = sp._graph_values(ed.deposition_rate)[o] - sp._graph_values(ed.erosion_rate)[o]   # midpoint rates
        # a consistency check of solve() (it applies the rates it stores), not a budget
        assert gsum(a * dh) == pytest.approx(dt * gsum(a * net), rel=1e-9)
        assert gmax(np.abs(dh[h0 <= 0.0])) == 0.0
    eroded, deposited, to_sea = balance()
    assert eroded == pytest.approx(deposited + to_sea, rel=1e-9)


def test_sediment_budget_closes_over_100_steps():
    """A dome with uplift, uneven rain and Yuan deposition (G = 1), outflow on the rim: summed over
    100 steps, eroded = deposited + exported, and the volume changes by uplift - exported."""
    mesh = uw.meshing.Annulus(radiusOuter=3.0, radiusInner=0.0, cellSize=0.15)
    sp = Quagmire(mesh, downhill_neighbours=2)
    x, y = mesh.X
    sp.set_topography(sympy.exp(-0.2 * (x**2 + y**2)))
    ed = ErosionDepositionPrecipitation(sp, precipitation=1.0 + 0.1 * x, m=0.5, n=1.0, d=0.42, erodibility=0.02,
                                        G=1.0, uplift=1.0e-2 * sp.mask.sym[0])
    o, a = sp._owned, sp.area[sp._owned]
    v0 = volume(sp)
    eroded = deposited = exported = uplifted = 0.0
    for _ in range(100):
        dt = 0.5 * ed.estimate_dt()
        ed.solve(timestep=dt)
        # the rates of the midpoint state that moved the surface; the rim does not move, so
        # sediment_to_outflow() is of that state too
        eroded += dt * gsum(a * sp._graph_values(ed.erosion_rate)[o])
        deposited += dt * gsum(a * sp._graph_values(ed.deposition_rate)[o])
        uplifted += dt * gsum(a * ed.uplift_rate()[o])
        exported += dt * ed.sediment_to_outflow()
    assert deposited > 0.1 * eroded and exported > 0.1 * eroded
    # routing weights sum to 1 and there are no pits: closes to round-off (measured 4e-16)
    assert eroded == pytest.approx(deposited + exported, rel=1e-9)
    assert volume(sp) - v0 == pytest.approx(uplifted - exported, abs=1e-9 * eroded)
