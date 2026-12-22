r"""Map projections: geographic data on a planar (projected) surface mesh, and back.

A surface mesh is planar Cartesian: distances, slopes and drainage areas come from its
coordinates, so those coordinates must be lengths. Longitude and latitude (EPSG:4326) are
angles: one degree of longitude is :math:`\cos\phi` times one degree of latitude, so a mesh in
degrees has slopes and areas that are wrong and direction-dependent. A regional surface is
therefore built in a *projected* coordinate reference system (CRS) in metres, and geographic
data (DEMs, observed streams) are transformed to it:

- a conformal projection such as UTM or GDA2020 MGA (EPSG:326zz / 327zz, 78zz) keeps angles,
  so flow directions; its scale factor is within 0.04 % of 1 in its zone;
- an equal-area projection such as Lambert azimuthal equal-area keeps areas exactly, so
  drainage areas; it distorts shapes away from its centre.

Coordinates here are always in the CRS's own units (metres for projected CRS, degrees for
EPSG:4326). The mesh itself may use underworld3 units: :func:`node_coordinates` gives the
nodes in metres either way.

Needs ``pyproj`` (``pip install pyproj``, or the ``geo`` extra); ``sample_raster`` also needs
``rasterio``.

Examples
--------
>>> crs = utm_crs(150.3, -35.6)                       # 'EPSG:32756' (WGS 84 / UTM 56S)
>>> x, y = transform(lon, lat, "EPSG:4326", crs)      # degrees -> metres
>>> lon, lat = node_lonlat(sp, crs)                   # the mesh nodes on the map
>>> write_streams_geojson("streams.geojson", sp, threshold=uw.quantity(0.25, "km**2"), crs=crs)
"""

from functools import lru_cache

import numpy as np

import underworld3 as uw

from ..units import to_model, to_physical

__all__ = ["transform", "utm_crs", "equal_area_crs", "scale_factors", "sample_lonlat_grid", "sample_raster",
           "node_coordinates", "node_lonlat", "stream_segments", "write_streams_geojson"]


def _pyproj():
    try:
        import pyproj
    except ImportError as error:                    # pragma: no cover
        raise ImportError("map projections need pyproj: pip install pyproj "
                          "(or ./install.sh --extras geo)") from error
    return pyproj


@lru_cache(maxsize=64)
def _transformer(from_crs, to_crs):
    pyproj = _pyproj()
    return pyproj.Transformer.from_crs(pyproj.CRS.from_user_input(from_crs),
                                       pyproj.CRS.from_user_input(to_crs), always_xy=True)


def _metres(value):
    """A length (quantity) in metres; plain numbers pass through."""
    if hasattr(value, "_pint_qty") or type(value).__name__ == "UnitAwareArray" or hasattr(value, "dimensionality"):
        from ..units import _as_pint
        return np.asarray(_as_pint(value).to("m").magnitude, dtype=float)
    return np.asarray(value, dtype=float)


def transform(x, y, from_crs, to_crs):
    """Transform points between coordinate reference systems.

    ``x, y`` are in the units of ``from_crs`` (longitude, latitude in degrees for
    ``"EPSG:4326"``; easting, northing in metres for a projected CRS; a length quantity is
    converted to metres). Any CRS pyproj accepts: ``"EPSG:4326"``, ``"EPSG:7856"``, a PROJ
    string, a ``pyproj.CRS``. Returns ``(x, y)`` in the units of ``to_crs``.
    """
    x, y = _metres(x), _metres(y)
    tx, ty = _transformer(str(from_crs), str(to_crs)).transform(x, y)
    return np.asarray(tx, dtype=float), np.asarray(ty, dtype=float)


def utm_crs(lon, lat, datum="WGS 84"):
    """The UTM zone CRS (``"EPSG:..."``) for a point, e.g. ``utm_crs(150.3, -35.6)`` -> ``"EPSG:32756"``.

    For Australia, the GDA2020 MGA zones (``datum="GDA2020"``) give EPSG:78zz, e.g. 7856.
    """
    pyproj = _pyproj()
    from pyproj.aoi import AreaOfInterest
    from pyproj.database import query_utm_crs_info

    zone = int(np.floor((float(lon) + 180.0) / 6.0)) % 60 + 1
    mga = {"GDA2020": 7800, "GDA94": 28300}            # Map Grid of Australia: EPSG:78zz, 283zz
    if datum in mga:
        if float(lat) > 0 or not 46 <= zone <= 59:
            raise ValueError(f"MGA ({datum}) covers Australia only, zones 46-59; got ({lon}, {lat})")
        return f"EPSG:{mga[datum] + zone}"
    found = query_utm_crs_info(datum_name=datum,
                               area_of_interest=AreaOfInterest(float(lon), float(lat), float(lon), float(lat)))
    if not found:
        raise ValueError(f"no UTM zone of datum {datum!r} covers ({lon}, {lat})")
    code = pyproj.CRS.from_epsg(found[0].code)
    return f"EPSG:{code.to_epsg()}"


def equal_area_crs(lon0, lat0):
    """A Lambert azimuthal equal-area CRS (PROJ string) centred on ``(lon0, lat0)``: true areas."""
    return f"+proj=laea +lat_0={float(lat0)} +lon_0={float(lon0)} +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"


def scale_factors(x, y, crs):
    """Linear and areal scale factors of a projected CRS at points ``(x, y)`` in that CRS.

    Returns ``(meridional_scale, parallel_scale, areal_scale)``: a length or area on the map
    is the true one times these. UTM: within 0.9996-1.0004 in its zone; equal-area: areal 1.
    """
    pyproj = _pyproj()
    lon, lat = transform(x, y, crs, "EPSG:4326")
    factors = pyproj.Proj(pyproj.CRS.from_user_input(crs)).get_factors(lon, lat)
    return (np.asarray(factors.meridional_scale), np.asarray(factors.parallel_scale),
            np.asarray(factors.areal_scale))


def sample_lonlat_grid(lon_axis, lat_axis, values, lon, lat):
    """Bilinear sample of a regular longitude-latitude grid (EPSG:4326) at points ``(lon, lat)``.

    ``values`` has shape ``(len(lat_axis), len(lon_axis))``; either axis may be descending
    (rasters usually store the northernmost row first).
    """
    from scipy.interpolate import RegularGridInterpolator

    lon_axis, lat_axis = np.asarray(lon_axis, float), np.asarray(lat_axis, float)
    values = np.asarray(values, float)
    if lat_axis[0] > lat_axis[-1]:
        lat_axis, values = lat_axis[::-1], values[::-1]
    if lon_axis[0] > lon_axis[-1]:
        lon_axis, values = lon_axis[::-1], values[:, ::-1]
    interpolate = RegularGridInterpolator((lat_axis, lon_axis), values, method="linear",
                                          bounds_error=False, fill_value=None)
    return interpolate(np.column_stack([np.ravel(lat), np.ravel(lon)])).reshape(np.shape(lon))


def sample_raster(path, x, y, crs):
    """Bilinear sample of a GeoTIFF (in any CRS) at points ``(x, y)`` given in ``crs``.

    The points are transformed to the raster's own CRS (read from the file) first, so a
    DEM in EPSG:4326 can be sampled at the nodes of a mesh in metres. Needs ``rasterio``.
    """
    import rasterio
    from scipy.interpolate import RegularGridInterpolator

    with rasterio.open(path) as src:
        raster_crs = src.crs.to_string()
        data = src.read(1).astype(float)
        if src.nodata is not None:
            data[data == src.nodata] = np.nan
        t = src.transform
        cols = t.c + t.a * (np.arange(src.width) + 0.5)
        rows = t.f + t.e * (np.arange(src.height) + 0.5)
    rx, ry = transform(x, y, crs, raster_crs)
    if rows[0] > rows[-1]:
        rows, data = rows[::-1], data[::-1]
    interpolate = RegularGridInterpolator((rows, cols), data, method="linear", bounds_error=False,
                                          fill_value=np.nan)
    return interpolate(np.column_stack([ry, rx]))


def node_coordinates(sp, units="m"):
    """Coordinates of the surface's graph nodes (``sp.coords``) as plain numbers in ``units``.

    ``sp.coords`` is in model units; with underworld3 reference quantities a model length
    is not a metre, so use this (or :func:`quagmire3.to_physical`) before projecting.
    """
    return np.asarray(to_physical(sp.coords, units).magnitude, dtype=float)


def node_lonlat(sp, crs):
    """Longitude and latitude (degrees) of the surface's graph nodes, for a mesh in projected ``crs``."""
    xy = node_coordinates(sp, "m")
    return transform(xy[:, 0], xy[:, 1], crs, "EPSG:4326")


def stream_segments(sp, threshold, units="m"):
    """The river network: one segment from each node with upstream area above ``threshold`` to its receiver.

    Parameters
    ----------
    threshold : float or quantity
        Upstream area (model units, or an area such as ``uw.quantity(0.25, "km**2")``).
    units : str
        Units of the returned coordinates.

    Returns
    -------
    segments : numpy.ndarray, shape (k, 2, 2)
        Start and end points (this rank's nodes; gather them for a whole map).
    area : numpy.ndarray, shape (k,)
        Upstream area of each segment's first node, in model units.
    """
    threshold = float(to_model(threshold, "m**2"))
    area = sp.cumulative_flow(sp.area)
    receiver = sp.down_neighbour[1]
    nodes = sp._owned[(area[sp._owned] > threshold) & (receiver[sp._owned] != sp._owned)]
    xy = node_coordinates(sp, units)[:, :2]
    return np.stack([xy[nodes], xy[receiver[nodes]]], axis=1), area[nodes]


def write_streams_geojson(path, sp, threshold, crs, to_crs="EPSG:4326", area_units="km**2"):
    """Write the river network as GeoJSON line segments, e.g. to compare with mapped streams in QGIS.

    ``crs`` is the projected CRS of the mesh (its coordinates in metres); the file is written
    in ``to_crs`` (EPSG:4326 by default, as GeoJSON expects; any CRS pyproj knows, with its
    name recorded in the file). Each segment carries its upstream area in ``area_units``.
    Collective: rank 0 writes the whole network.
    """
    import json

    segments, area = stream_segments(sp, threshold, units="m")
    area = np.asarray(to_physical(area, area_units).magnitude) if area.size else area
    parts = uw.mpi.comm.gather((segments, area), root=0)
    if uw.mpi.rank != 0:
        return None
    segments = np.concatenate([p[0] for p in parts]) if parts else np.zeros((0, 2, 2))
    area = np.concatenate([p[1] for p in parts]) if parts else np.zeros(0)
    if str(to_crs) != str(crs):
        x, y = transform(segments[..., 0].ravel(), segments[..., 1].ravel(), crs, to_crs)
        segments = np.stack([x, y], axis=-1).reshape(segments.shape)
    features = [{"type": "Feature",
                 "properties": {f"area_{area_units.replace('**', '')}": float(a)},
                 "geometry": {"type": "LineString", "coordinates": seg.tolist()}}
                for seg, a in zip(segments, area)]
    collection = {"type": "FeatureCollection", "features": features}
    if str(to_crs) != "EPSG:4326":
        collection["crs"] = {"type": "name", "properties": {"name": str(to_crs)}}
    with open(path, "w") as f:
        json.dump(collection, f)
    return path
