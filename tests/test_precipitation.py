"""Tests for sp.diffuse, point-cloud meshes and ErosionDepositionPrecipitation.

* ``sp.diffuse`` starts the diffusion solver from the current topography: with
  a vanishing diffusivity an external change (erosion) survives the solve
  (a plain ``solver.solve`` would restore the solver's stored history);
* a point-cloud mesh routes all its area out through its ``Outflow`` nodes;
* erosion with uniform rain and ``d = 0`` equals the stream-power law
  :math:`\\epsilon (P A)^m S^n` computed by hand;
* :math:`P^d` scales erosion by :math:`P^d` exactly;
* the Yuan et al. (2019) deposition conserves sediment:
  eroded = deposited + sediment leaving through the outflow nodes;
* a wet season of fraction :math:`f` scales erosion by :math:`f^{1-d-m}`.
"""

import os
import sys

import numpy as np
import pytest
import sympy

import underworld3 as uw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from quagmire3 import Quagmire, ErosionDepositionPrecipitation  # noqa: E402

pytestmark = pytest.mark.level_1


def _sum(values):
    return uw.mpi.comm.allreduce(float(np.sum(values)))


@pytest.fixture(scope="module")
def dome():
    mesh = uw.meshing.Annulus(radiusOuter=3.0, radiusInner=0.0, cellSize=0.15)
    sp = Quagmire(mesh, downhill_neighbours=2)
    x, y = mesh.X
    sp.set_topography(sympy.exp(-0.2 * (x**2 + y**2)))
    return sp


def test_diffuse_keeps_external_changes():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=0.1)
    sp = Quagmire(mesh)
    x, y = mesh.X
    sp.set_topography(1.0 + x)
    hillslope = uw.systems.Diffusion(mesh, sp.topography, theta=0.5)
    hillslope.constitutive_model = uw.constitutive_models.DiffusionModel
    hillslope.constitutive_model.Parameters.diffusivity = 1.0e-12
    sp.diffuse(hillslope, 1.0)
    before = np.array(sp.topography.array[:, 0, 0])
    sp.set_topography(before - 0.5)                      # "erosion"
    sp.diffuse(hillslope, 1.0)
    assert np.allclose(sp.topography.array[:, 0, 0], before - 0.5, atol=1e-6)


def test_point_cloud_mesh_drains_through_outflow():
    rng = np.random.default_rng(0)
    pts = rng.uniform(-1.0, 1.0, size=(1500, 2))
    edge = np.linspace(-1.0, 1.0, 30)
    ring = np.vstack([np.c_[edge, -np.ones(30)], np.c_[edge, np.ones(30)],
                      np.c_[-np.ones(28), edge[1:-1]], np.c_[np.ones(28), edge[1:-1]]])
    xy = np.vstack((pts, ring))
    bmask = np.r_[np.ones(len(pts), bool), np.zeros(len(ring), bool)]
    mesh = uw.meshing.DelaunayMesh(xy[:, 0], xy[:, 1], on_boundary=~bmask, boundary_name="Outflow")
    sp = Quagmire(mesh, downhill_neighbours=1)
    x, y = mesh.X
    sp.set_topography(2.0 - x**2 - y**2)                  # a dome: everything runs to the rim
    total = _sum(sp.area[sp._owned])                     # owned graph nodes: no ghost counted twice
    outflow = sp._outflow_points()                        # owned outflow graph nodes
    upstream = sp._graph_values(sp.upstream_area)
    assert np.isclose(total, 4.0, rtol=1e-10)
    assert np.isclose(_sum(upstream[outflow]), total, rtol=1e-8)
    assert sp.identify_global_low_points() == 0


@pytest.mark.parametrize("slope", ["downstream", "nodal"])
def test_erosion_matches_stream_power_by_hand(dome, slope):
    ed = ErosionDepositionPrecipitation(dome, precipitation=2.0, m=0.5, n=1.0, d=0.0, erodibility=0.3,
                                        slope=slope)
    erosion, _ = ed.update_rates()                       # graph arrays
    A = dome._graph_values(dome.upstream_area)
    S = dome.downstream_slope() if slope == "downstream" else dome._graph_values(dome.slope)
    M = dome._graph_values(dome.mask)
    owned = dome._owned
    assert np.allclose(erosion[owned], (0.3 * (2.0 * A) ** 0.5 * S * M)[owned], rtol=1e-10, atol=1e-14)


def test_precipitation_factor(dome):
    ed = ErosionDepositionPrecipitation(dome, precipitation=2.0, m=0.5, n=1.0, d=0.0, erodibility=1.0)
    e0 = np.array(ed.update_rates()[0])
    ed.d = 0.42
    e1 = np.array(ed.update_rates()[0])
    assert np.allclose(e1, 2.0 ** 0.42 * e0, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("G", [0.5, 2.0])
def test_deposition_conserves_sediment(dome, G):
    x, y = dome.mesh.X
    ed = ErosionDepositionPrecipitation(dome, precipitation=1.0 + 0.5 * x, m=0.5, n=1.0, d=0.42,
                                        erodibility=1.0, G=G)
    erosion, deposition = ed.update_rates()
    owned = dome._owned
    eroded = _sum((erosion * dome.area)[owned])
    deposited = _sum((deposition * dome.area)[owned])
    assert deposited > 0.0
    assert np.isclose(eroded, deposited + ed.sediment_to_outflow(), rtol=1e-6)


def test_wet_season_scaling(dome):
    f, d, m = 0.25, 0.42, 0.5
    ed = ErosionDepositionPrecipitation(dome, precipitation=1.0, m=m, n=1.0, d=d, erodibility=1.0)
    even = np.array(ed.update_rates()[0])
    ed.precipitation = [(1.0 / f, f), (0.0, 1.0 - f)]
    seasonal = np.array(ed.update_rates()[0])
    assert np.allclose(seasonal, f ** (1.0 - d - m) * even, rtol=1e-10, atol=1e-15)
