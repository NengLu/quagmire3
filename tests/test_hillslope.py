"""quagmire3.systems.HillslopeDiffusion: the same creep as a hand-built uw.systems.Diffusion,
volume conserved with closed boundaries, and the nonlinear / threshold diffusivity laws."""
import os
import sys

import numpy as np
import pytest
import sympy

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import underworld3 as uw  # noqa: E402
from quagmire3 import Quagmire, HillslopeDiffusion  # noqa: E402

pytestmark = pytest.mark.level_1


def _surface():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=0.05)
    sp = Quagmire(mesh, downhill_neighbours=1)
    x, y = mesh.X
    sp.set_topography(sympy.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.02))
    return sp


def _volume(sp):
    local = float(np.sum(sp._graph_values(sp.topography)[sp._owned] * sp.area[sp._owned]))
    return uw.mpi.comm.allreduce(local) if uw.mpi.size > 1 else local


def test_linear_matches_hand_built_diffusion():
    sp_a, sp_b = _surface(), _surface()
    hill = HillslopeDiffusion(sp_a, diffusivity=1.0e-2)
    manual = uw.systems.Diffusion(sp_b.mesh, sp_b.topography, theta=0.5)
    manual.constitutive_model = uw.constitutive_models.DiffusionModel
    manual.constitutive_model.Parameters.diffusivity = 1.0e-2

    v0 = _volume(sp_a)
    dt = hill.estimate_dt()
    for _ in range(5):
        hill.solve(timestep=dt)
        sp_b.diffuse(manual, dt)
    a = np.asarray(sp_a.topography.array[:, 0, 0])
    b = np.asarray(sp_b.topography.array[:, 0, 0])
    assert np.allclose(a, b, atol=1e-10)
    assert a.max() < 0.99                                     # the bump has spread
    assert _volume(sp_a) == pytest.approx(v0, rel=1e-6)       # closed boundaries: no flux out
    assert np.allclose(hill.diffusivity(), 1.0e-2)


@pytest.mark.parametrize("law", ["nonlinear", "threshold"])
def test_slope_dependent_laws(law):
    sp = _surface()
    hill = HillslopeDiffusion(sp, diffusivity=1.0e-3, law=law, critical_slope=2.0, kappa_1=1.0e-1, width=0.5)
    kappa = hill.diffusivity()
    slope = np.asarray(sp.slope.array[:, 0, 0])
    if law == "nonlinear":
        expected = 1.0e-3 / (1 - np.minimum((slope / 2.0) ** 2, 0.99))
    else:
        expected = 1.0e-3 + 0.05 * (1 + np.tanh((slope - 2.0) / 0.5))
    assert np.allclose(kappa, expected, rtol=1e-12)
    assert kappa.max() > 1.5 * kappa.min()                    # depends on the slope
    # faster creep where the slope is steep: the bump falls more than with kappa_0 alone
    linear = _surface()
    HillslopeDiffusion(linear, diffusivity=1.0e-3).solve(timestep=1.0)
    v0 = _volume(sp)
    hill.solve(timestep=1.0)
    assert _volume(sp) == pytest.approx(v0, rel=1e-5)
    assert sp.topography.array[:, 0, 0].max() < linear.topography.array[:, 0, 0].max() - 1e-3
    hill.kappa_0.sym = 2.0e-3                                 # parameters are uw.expressions
    assert hill.diffusivity().min() > kappa.min()
