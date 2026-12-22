"""1. Import: the package, its six modules, the names at the top, and what it needs from underworld3."""

import importlib
import os
import subprocess
import sys

import pytest
import underworld3 as uw

import quagmire3

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]

STEPS = ["mesh", "flow", "systems", "coupling", "analysis", "vis"]

# where each public name is defined
HOMES = {
    "Quagmire": "flow", "ntriw": "flow",
    "ErosionDeposition": "systems.fluvial", "ErosionDepositionPrecipitation": "systems.fluvial",
    "HillslopeDiffusion": "systems.hillslope",
    "lonlat_to_xyz": "mesh.meshing", "interpolate_points": "mesh.meshing", "mesh_from_points": "mesh.meshing",
    "read_geotiff": "mesh.dem", "sample_global_raster": "mesh.dem",
    "ModelOutput": "analysis.outputs", "write_output": "analysis.outputs",
    "RiverNetwork": "analysis.network", "Channel": "analysis.network", "tree_integral": "analysis.network",
    "Basins": "analysis.basins", "SedimentBudget": "analysis.sediment",
    "plot_fields": "vis.maps", "plot_chi_map": "vis.maps", "plot_basins": "vis.maps",
    "plot_profiles": "vis.profiles", "plot_sediment_budget": "vis.profiles",
    "plot_globe": "vis.globe",
}


def test_version_and_steps():
    assert quagmire3.__version__ == "0.2.0"
    for name in STEPS:
        assert getattr(quagmire3, name).__name__ == f"quagmire3.{name}"


def test_every_top_level_name_resolves():
    missing = [name for name in quagmire3.__all__ if getattr(quagmire3, name, None) is None]
    assert not missing
    assert len(set(quagmire3.__all__)) == len(quagmire3.__all__)


@pytest.mark.parametrize("name", sorted(HOMES))
def test_names_live_in_their_step(name):
    home = importlib.import_module(f"quagmire3.{HOMES[name]}")
    assert getattr(quagmire3, name) is getattr(home, name)


def test_each_subpackage_exports_what_it_lists():
    for name in ("mesh", "systems", "analysis", "vis"):
        module = getattr(quagmire3, name)
        assert all(hasattr(module, n) for n in module.__all__)


def test_coupling_names_are_loaded_on_use():
    coupling = quagmire3.coupling
    assert {"UwspSurface", "TectonicSurfaceCoupler", "SurfaceInterpolator"} <= set(coupling.__all__)
    with pytest.raises(AttributeError):
        coupling.no_such_name


def test_underworld3_has_what_quagmire3_needs():
    importlib.import_module("underworld3.utilities._plex_topology")
    importlib.import_module("underworld3.coupling.lem")


def test_the_old_name_is_gone():
    with pytest.raises(ImportError):
        importlib.import_module("uwsp")


@pytest.mark.skipif(uw.mpi.size > 1, reason="starts a separate Python process")
def test_import_does_not_load_plotting_libraries():
    """matplotlib, cartopy, pyvista and pandas are imported only by the functions that need them."""
    src = os.path.join(os.path.dirname(__file__), "..", "src")
    # A finder that records imports asked for by quagmire3 itself, not a look in sys.modules:
    # underworld3 may load these, and a quagmire3 try/except ImportError would hide a block.
    code = """
import sys
BLOCKED = ("matplotlib.pyplot", "cartopy", "pyvista", "pandas")
asked = []
class Block:
    def find_spec(self, name, path=None, target=None):
        if name in BLOCKED or name.split(".")[0] in BLOCKED:
            f = sys._getframe(1)
            while f and f.f_globals.get("__name__", "").startswith(("importlib", "_frozen_importlib")):
                f = f.f_back
            if f and f.f_globals.get("__name__", "").startswith("quagmire3"):
                asked.append(name)
            raise ImportError(name)
sys.meta_path.insert(0, Block())
import quagmire3
assert not asked, asked
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([src, os.environ.get("PYTHONPATH", "")]))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
