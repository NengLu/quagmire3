"""Physical units and map projections (``quagmire3.units``, ``quagmire3.mesh.geo``).

* quantities convert to model units (SI without reference quantities) and back; a quantity of
  the wrong dimension is refused; the erodibility units follow the stream-power exponents;
* a surface-process run given in physical units gives the same physical result whatever the
  reference quantities (run in subprocesses: the reference quantities belong to the whole model);
* projections: UTM / MGA zones, a transform round trip, a projected scale factor, a bilinear
  longitude-latitude grid sample (exact for a linear field), node longitudes and latitudes, and
  the river network written as GeoJSON.
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest
import underworld3 as uw

import quagmire3
from quagmire3 import Quagmire, to_model, to_physical, erodibility_units
from _helpers import gsum, shared_path

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]

HERE = os.path.dirname(os.path.abspath(__file__))
pyproj = pytest.importorskip("pyproj", reason="map projections need pyproj")


# ------------------------------------------------------------------ units

def test_quantities_convert_to_model_units_and_back():
    if uw.get_default_model().get_reference_quantities():
        pytest.skip("this session has reference quantities; the SI case needs none")
    assert to_model(uw.quantity(3.0, "km")) == pytest.approx(3000.0)              # SI without references
    assert to_model(2.5) == 2.5 and to_model(None) is None                       # numbers pass through
    assert np.allclose(to_model(np.array([1.0, 2.0]) * uw.units("km")), [1000.0, 2000.0])
    assert to_physical(1500.0, "km").magnitude == pytest.approx(1.5)
    assert to_model(uw.quantity(1.0, "mm/yr"), "m/yr") == pytest.approx(1e-3 / 3.15576e7, rel=1e-6)
    with pytest.raises(ValueError):
        to_model(uw.quantity(1.0, "m"), "yr")                                    # wrong dimension


def test_erodibility_units_follow_the_exponents():
    ureg = uw.units
    k = ureg.Quantity(1.0, erodibility_units(m=0.5, d=0.0))
    assert (k / ureg.Quantity(1.0, "m**-0.5 * yr**-0.5")).to("dimensionless").magnitude == pytest.approx(1.0)
    # E = K P^d (PA)^m S^n is a rate for any m, d
    for m, d in ((0.5, 0.0), (0.4, 0.42), (1.0, 0.0)):
        rate = (ureg.Quantity(1.0, erodibility_units(m, d)) * ureg.Quantity(1.0, "m/yr") ** d
                * ureg.Quantity(1.0, "m**3/yr") ** m)
        dims = dict(rate.dimensionality)
        assert dims.get("[length]", 0) == pytest.approx(1.0) and dims.get("[time]", 0) == pytest.approx(-1.0)
        assert to_model(ureg.Quantity(2.0, erodibility_units(m, d)), erodibility_units(m, d)) > 0


_SCALED_RUN = r"""
import sys, numpy as np, underworld3 as uw
sys.path.insert(0, sys.argv[2])
import quagmire3 as q
uw.get_default_model().set_reference_quantities(length=uw.quantity(float(sys.argv[1]), "km"),
                                                time=uw.quantity(1, "Myr"))
km = uw.units.km
mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0 * km, 0 * km), maxCoords=(20 * km, 10 * km),
                                         cellSize=1 * km, regular=True)
sp = q.Quagmire(mesh, downhill_neighbours=1)
x, y = np.asarray(mesh.X.coords).T                                  # metres
sp.set_topography((100 * np.sin(np.pi * x / 2e4) * np.sin(np.pi * y / 1e4) + np.sin(0.0037 * x + 0.0021 * y))
                  * uw.units.m)
rivers = q.ErosionDepositionPrecipitation(sp, precipitation=uw.quantity(1, "m/yr"), m=0.5, n=1, d=0,
                                          erodibility=uw.quantity(5e-6, q.erodibility_units(0.5, 0)),
                                          uplift=uw.quantity(1, "mm/yr"))
hill = q.HillslopeDiffusion(sp, diffusivity=uw.quantity(0.01, "m**2/yr"))
for _ in range(3):
    rivers.solve(timestep=uw.quantity(5, "kyr"))
    hill.solve(timestep=uw.quantity(5, "kyr"))
xy = q.node_coordinates(sp, "m")
h = q.to_physical(sp._height, "m").magnitude
order = np.lexsort((np.round(xy[:, 1], 3), np.round(xy[:, 0], 3)))
np.save(sys.argv[3], np.column_stack([xy[order], h[order]]))
"""


@pytest.mark.serial
@pytest.mark.skipif(uw.mpi.size > 1, reason="runs its own serial processes")
def test_physical_results_do_not_depend_on_the_reference_quantities(tmp_path):
    script = tmp_path / "scaled_run.py"
    script.write_text(_SCALED_RUN)
    results = []
    for length in ("10", "1"):
        out = tmp_path / f"run_{length}.npy"
        run = subprocess.run([sys.executable, str(script), length, os.path.join(HERE, "..", "src"), str(out)],
                             capture_output=True, text=True, timeout=600)
        assert run.returncode == 0, run.stderr[-2000:]
        results.append(np.load(out))
    a, b = results
    assert np.allclose(a[:, :2], b[:, :2], atol=1e-6)                     # the same nodes, in metres
    assert np.allclose(a[:, 2], b[:, 2], rtol=1e-8, atol=1e-8)          # the same heights, in metres
    assert a[:, 2].max() > 100.0                                          # uplift over 15 kyr shows


# ------------------------------------------------------------------ projections

def test_utm_and_mga_zones():
    assert quagmire3.utm_crs(150.3, -35.6) == "EPSG:32756"
    assert quagmire3.utm_crs(150.3, -35.6, datum="GDA2020") == "EPSG:7856"
    assert quagmire3.utm_crs(150.3, -35.6, datum="GDA94") == "EPSG:28356"
    assert quagmire3.utm_crs(10.0, 50.0) == "EPSG:32632"


def test_transform_round_trip_and_scale():
    lon = np.array([150.0, 150.3, 150.6])
    lat = np.array([-35.4, -35.6, -35.8])
    x, y = quagmire3.transform_crs(lon, lat, "EPSG:4326", "EPSG:7856")
    assert np.all((x > 1e5) & (x < 9e5)) and np.all(y > 5e6)
    lon2, lat2 = quagmire3.transform_crs(x, y, "EPSG:7856", "EPSG:4326")
    assert np.allclose(lon2, lon, atol=1e-9) and np.allclose(lat2, lat, atol=1e-9)
    k, h, areal = quagmire3.scale_factors(x, y, "EPSG:7856")
    assert np.all(np.abs(k - 1) < 1e-3) and np.allclose(areal, k * h)
    laea = quagmire3.equal_area_crs(150.3, -35.6)
    xe, ye = quagmire3.transform_crs(lon, lat, "EPSG:4326", laea)
    assert np.allclose(quagmire3.scale_factors(xe, ye, laea)[2], 1.0, atol=1e-9)    # equal area


def test_lonlat_grid_sample_is_exact_for_a_linear_field():
    lon_axis = np.linspace(150.0, 151.0, 21)
    lat_axis = np.linspace(-35.0, -36.0, 31)                           # descending, as rasters store it
    lon_grid, lat_grid = np.meshgrid(lon_axis, lat_axis)
    values = 3.0 * lon_grid - 2.0 * lat_grid
    lon = np.array([150.13, 150.77, 150.5])
    lat = np.array([-35.21, -35.93, -35.5])
    assert np.allclose(quagmire3.sample_lonlat_grid(lon_axis, lat_axis, values, lon, lat), 3 * lon - 2 * lat)


def test_node_lonlat_and_streams_as_geojson(tmp_path):
    crs = "EPSG:7856"
    x0, y0 = quagmire3.transform_crs(150.3, -35.6, "EPSG:4326", crs)
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(float(x0), float(y0)),
                                             maxCoords=(float(x0) + 4000.0, float(y0) + 2000.0),
                                             cellSize=200.0, regular=False)
    sp = Quagmire(mesh, downhill_neighbours=1)
    X = np.asarray(sp.topography.coords)
    sp.set_topography(0.01 * (X[:, 0] - x0) + 0.02 * np.abs(X[:, 1] - y0 - 1000.0))
    lon, lat = quagmire3.node_lonlat(sp, crs)
    assert np.all((lon > 150.29) & (lon < 150.36)) and np.all((lat > -35.61) & (lat < -35.57))
    path = os.path.join(shared_path(tmp_path), "streams.geojson")
    quagmire3.write_streams_geojson(path, sp, threshold=uw.quantity(0.2, "km**2"), crs=crs)
    uw.mpi.barrier()
    with open(path) as f:
        streams = json.load(f)
    segments = np.array([feature["geometry"]["coordinates"] for feature in streams["features"]])
    assert len(segments) > 0
    assert np.all((segments[..., 0] > 150.29) & (segments[..., 0] < 150.36))
    areas = [feature["properties"]["area_km2"] for feature in streams["features"]]
    assert min(areas) > 0.2 and max(areas) <= 8.0 + 1e-9
    assert len(segments) == gsum(len(quagmire3.stream_segments(sp, 2e5)[0]))
