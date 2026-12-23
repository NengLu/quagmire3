"""``view()`` and ``describe()``: documentation and descriptions, as underworld3 has them.

* ``quagmire3.view`` shows the documentation of the package, a class, a function and a method,
  and ``Class.view()`` that of its class;
* the processes, the surface and the analysis objects describe their equations, inputs and
  settings, shown with underworld3's renderer and, without it, with quagmire3's own.
"""

import sys

import pytest
import sympy
import underworld3 as uw

import quagmire3
from quagmire3 import (Quagmire, ErosionDeposition, ErosionDepositionPrecipitation, HillslopeDiffusion,
                       RiverNetwork, Basins, SedimentBudget, ModelOutput, write_output)
from _helpers import shared_path

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]


@pytest.fixture(scope="module")
def dome():
    mesh = uw.meshing.Annulus(radiusOuter=3.0, radiusInner=0.0, cellSize=0.3)
    sp = Quagmire(mesh, downhill_neighbours=2)
    x, y = mesh.X
    sp.set_topography(sympy.exp(-0.2 * (x**2 + y**2)))
    return sp


def shown(capsys, show, *args):
    """What ``show(*args)`` prints; None off rank 0, which prints nothing."""
    show(*args)
    out = capsys.readouterr().out
    return out if uw.mpi.rank == 0 else None


def test_documentation_of_the_package_classes_functions_and_methods(capsys):
    for obj, expected in ((None, "quagmire3.view(x)"), (Quagmire, "downhill_neighbours"),
                          (Quagmire.upstream_integral, "upstream_integral(self"),
                          (quagmire3.DelaunayMesh, "DelaunayMesh(x, y"), (RiverNetwork, r"$\chi$")):
        out = shown(capsys, quagmire3.view, obj, "markdown")
        assert out is None or expected in out, (obj, expected)
    out = shown(capsys, RiverNetwork.view, "text")                 # on the class: its documentation
    assert out is None or out.startswith("RiverNetwork(sp, area_threshold")


@pytest.mark.parametrize("renderer", ["underworld3", "quagmire3"])
def test_objects_describe_themselves(dome, capsys, monkeypatch, tmp_path, renderer):
    if renderer == "quagmire3":
        monkeypatch.setitem(sys.modules, "underworld3.utilities.describe", None)
    else:
        pytest.importorskip("underworld3.utilities.describe")
    network = RiverNetwork(dome)
    budget = SedimentBudget(dome)
    budget.add(0.0)
    out_dir = shared_path(tmp_path)
    write_output(dome, "view", 0, time=0.0, outputPath=out_dir)
    objects = [
        (ErosionDeposition(dome, rainfall=1.5, m=0.5, n=1.0, efficiency=0.2, deposition_law="transport_limited"),
         [r"\dot\varepsilon", "K = 0.2", r"\alpha"]),
        (ErosionDepositionPrecipitation(dome, precipitation=[(2.0, 0.25), (0.5, 0.75)], G=1.0, uplift=1e-4),
         [r"\epsilon = 4e-06", "Q_s", "seasons"]),
        (HillslopeDiffusion(dome, diffusivity=0.01, law="nonlinear", critical_slope=0.6),
         [r"\kappa_0 = 0.01", "S_c = 0.6"]),
        (dome, ["w_{ik}", "the 2 steepest neighbours"]),
        (network, [r"\chi(x)", r"\theta_{\mathrm{ref}} = 0.45"]),
        (network.trunk(), ["channel trunk 0"]),
        (Basins(network), [r"R_e", "hypsometric_integral"]),
        (budget, [r"\Delta z_i(t)", "steps: 1"]),
        (ModelOutput("view", outputPath=out_dir), ["model output view", "steps: 1"]),
    ]
    for obj, expected in objects:
        assert obj.describe()["summary"]
        out = shown(capsys, obj.view, "markdown")
        for text in [] if out is None else expected:
            assert text in out, (type(obj).__name__, text)
        out = shown(capsys, quagmire3.view, obj, "text")
        assert out is None or (out.strip() and "$$" not in out)
