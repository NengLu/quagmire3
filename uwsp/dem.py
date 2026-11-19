"""Sample a global elevation grid (GeoTIFF) at the nodes of a surface mesh."""

import numpy as np


def lonlat(coords):
    """Longitude and latitude (degrees) of points given in 3-D Cartesian coordinates."""
    coords = np.asarray(coords)
    radius = np.linalg.norm(coords, axis=1)
    lon = np.degrees(np.arctan2(coords[:, 1], coords[:, 0]))
    lat = np.degrees(np.arcsin(np.clip(coords[:, 2] / radius, -1.0, 1.0)))
    return lon, lat


def sample_global_raster(path, lon, lat, resolution=None):
    r"""Bilinear sample of a global longitude-latitude GeoTIFF (e.g. ETOPO1).

    Parameters
    ----------
    path : str
        GeoTIFF covering the globe in geographic coordinates (degrees).
    lon, lat : numpy.ndarray
        Sample points, degrees.
    resolution : float, optional
        Grid spacing in degrees to average the raster down to before sampling.
        Set it to about the mesh spacing: averaging (rather than point
        sampling) the 1-arc-minute grid avoids aliasing short-wavelength relief
        onto a coarse mesh, and the full ETOPO1 grid (~470 MB) is never
        loaded. ``None`` reads the raster at full resolution.

    Returns
    -------
    numpy.ndarray
        Raster values (for ETOPO, metres) at the points.

    Notes
    -----
    Needs ``rasterio`` (``pixi add rasterio`` / ``conda install -c conda-forge
    rasterio``). The grid is wrapped in longitude, so points near the
    180-degree meridian are interpolated across it; latitudes beyond the first
    and last row of cell centres take the edge row.
    """
    import rasterio
    from rasterio.enums import Resampling
    from scipy.interpolate import RegularGridInterpolator

    with rasterio.open(path) as src:
        if resolution is None:
            height, width = src.height, src.width
        else:
            height = max(2, int(round((src.bounds.top - src.bounds.bottom) / resolution)))
            width = max(2, int(round((src.bounds.right - src.bounds.left) / resolution)))
        data = src.read(1, out_shape=(height, width), resampling=Resampling.average).astype(float)
        if src.nodata is not None:
            data[data == src.nodata] = np.nan
        left, top = src.bounds.left, src.bounds.top
        dlon = (src.bounds.right - src.bounds.left) / width
        dlat = (src.bounds.top - src.bounds.bottom) / height

    lons = left + dlon * (np.arange(width) + 0.5)
    lats = top - dlat * (np.arange(height) + 0.5)
    lats, data = lats[::-1], data[::-1]              # ascending latitude

    # periodic in longitude: one wrapped column on each side
    lons = np.concatenate(([lons[-1] - 360.0], lons, [lons[0] + 360.0]))
    data = np.concatenate((data[:, -1:], data, data[:, :1]), axis=1)

    interpolate = RegularGridInterpolator((lats, lons), data, method="linear")
    lon = (np.asarray(lon) - lons[1]) % 360.0 + lons[1]
    lat = np.clip(np.asarray(lat), lats[0], lats[-1])
    return interpolate(np.column_stack([lat, lon]))


def read_geotiff(path, window=None):
    """Read band 1 of a GeoTIFF with its pixel coordinates.

    The replacement for the ``gdal.Open`` / ``GetGeoTransform`` block of the
    Quagmire worked examples.

    Parameters
    ----------
    path : str
    window : tuple of float, optional
        ``(left, bottom, right, top)`` in the raster's coordinates: read only
        that part (e.g. Australia out of the global ETOPO1 grid).

    Returns
    -------
    height : numpy.ndarray, shape (rows, cols)
        Raster values, first row at the top (north), as the file stores them.
    x, y : numpy.ndarray, shape (rows, cols)
        Coordinates of each pixel (upper-left corner, like the examples'
        ``np.meshgrid(np.arange(left, right, hres), np.arange(top, bottom, vres))``).
    extent : tuple
        ``(left, right, bottom, top)``, the ``extent`` for ``imshow`` / cartopy.
    """
    import rasterio
    from rasterio.windows import from_bounds

    with rasterio.open(path) as src:
        win = None if window is None else from_bounds(*window, transform=src.transform)
        if win is not None:
            win = win.round_offsets().round_lengths()
        height = src.read(1, window=win)
        transform = src.window_transform(win) if win is not None else src.transform

    rows, cols = height.shape
    left, top = transform.c, transform.f
    hres, vres = transform.a, transform.e
    x, y = np.meshgrid(left + hres * np.arange(cols), top + vres * np.arange(rows))
    extent = (left, left + hres * cols, top + vres * rows, top)
    return height, x, y, extent


def write_geotiff(path, array, like, nodata=None):
    """Write ``array`` as a float32 GeoTIFF with the georeferencing of the file ``like``."""
    import rasterio

    with rasterio.open(like) as src:
        profile = src.profile.copy()
    profile.update(dtype="float32", count=1, compress="deflate")
    if nodata is not None:
        profile.update(nodata=nodata)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(np.asarray(array, dtype=np.float32), 1)
