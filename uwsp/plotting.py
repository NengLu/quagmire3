"""Quick matplotlib views of fields on a :class:`uwsp.Quagmire` surface (serial).

Flat meshes are drawn in their own x, y coordinates. Surfaces embedded in 3-D
(``cdim=3``, e.g. ``SphericalManifold``) are drawn as a longitude-latitude map;
triangles that straddle the 180-degree meridian are left out.
"""

import numpy as np


def _values(field):
    """Nodal values of a MeshVariable or an array."""
    if hasattr(field, "array"):
        return np.asarray(field.array[:, 0, 0])
    return np.asarray(field).reshape(-1)


def map_coordinates(sp):
    """2-D plotting coordinates of the nodes and a matplotlib Triangulation.

    Returns ``(xy, triangulation)``: x, y for a flat mesh, or longitude and
    latitude in degrees for a surface in 3-D.
    """
    import matplotlib.tri as mtri

    coords = np.asarray(sp.topography.coords)
    cells = sp.simplices
    if coords.shape[1] == 2:
        return coords, mtri.Triangulation(coords[:, 0], coords[:, 1], cells)

    radius = np.linalg.norm(coords, axis=1)
    lon = np.degrees(np.arctan2(coords[:, 1], coords[:, 0]))
    lat = np.degrees(np.arcsin(np.clip(coords[:, 2] / radius, -1.0, 1.0)))
    span = lon[cells].max(axis=1) - lon[cells].min(axis=1)
    xy = np.column_stack([lon, lat])
    return xy, mtri.Triangulation(lon, lat, cells, mask=span > 180.0)


def plot_fields(sp, fields, cmap="viridis", vmin=None, vmax=None, points=None,
                ncols=3, panel_size=5.0, shading="gouraud"):
    """Plot one or more nodal fields side by side with ``tripcolor``.

    Parameters
    ----------
    sp : uwsp.Quagmire
    fields : dict
        ``{title: MeshVariable or nodal array}``.
    cmap, vmin, vmax : str or dict, float or dict
        A single value for every panel, or a dict keyed by title.
    points : dict, optional
        ``{label: node indices}`` drawn as markers on every panel
        (for example low points or outflow points).

    Returns
    -------
    fig, axes
    """
    import matplotlib.pyplot as plt

    xy, triangulation = map_coordinates(sp)
    titles = list(fields)
    ncols = min(ncols, len(titles))
    nrows = int(np.ceil(len(titles) / ncols))
    aspect = 2.0 if np.asarray(sp.topography.coords).shape[1] == 3 else 1.0
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_size * ncols * 1.15 * aspect, panel_size * nrows),
                             squeeze=False)

    def pick(option, title):
        return option.get(title) if isinstance(option, dict) else option

    markers = ["o", "s", "^", "v", "D"]
    for ax, title in zip(axes.ravel(), titles):
        im = ax.tripcolor(triangulation, _values(fields[title]), shading=shading,
                          cmap=pick(cmap, title), vmin=pick(vmin, title), vmax=pick(vmax, title))
        fig.colorbar(im, ax=ax, shrink=0.8)
        for k, (label, nodes) in enumerate((points or {}).items()):
            nodes = np.asarray(nodes, dtype=int)
            ax.scatter(xy[nodes, 0], xy[nodes, 1], s=12, marker=markers[k % len(markers)], label=label)
        if points:
            ax.legend(loc="lower right", fontsize=8)
        ax.set_aspect("equal")
        ax.set_title(title)
        if np.asarray(sp.topography.coords).shape[1] == 3:
            ax.set_xlabel("longitude")
            ax.set_ylabel("latitude")
    for ax in axes.ravel()[len(titles):]:
        ax.set_visible(False)
    return fig, axes


def plot_global_fields(sp, fields, projection=None, cmap="viridis", vmin=None, vmax=None,
                       points=None, ncols=2, panel_width=7.0, coastlines=True, gridlines=True):
    """Map nodal fields of a spherical surface with cartopy.

    Each field is drawn with ``tripcolor`` on the mesh triangles in the chosen
    map projection (default Robinson), with coastlines and a graticule.
    Triangles that straddle the 180-degree meridian are left out.

    Parameters
    ----------
    sp : uwsp.Quagmire
        A Quagmire surface on a mesh embedded in 3-D (``cdim=3``).
    fields : dict
        ``{title: MeshVariable or nodal array}``; ``NaN`` values are not drawn.
    projection : cartopy.crs.Projection, optional
        Map projection; default ``cartopy.crs.Robinson()``.
    cmap, vmin, vmax : str/float or dict keyed by title
    points : dict, optional
        ``{label: node indices}`` drawn as markers.
    coastlines : bool
        Draw Natural Earth coastlines (cartopy downloads them on first use).

    Returns
    -------
    fig, axes
    """
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs

    if np.asarray(sp.topography.coords).shape[1] != 3:
        raise ValueError("plot_global_fields needs a surface embedded in 3-D; use plot_fields")

    projection = projection or ccrs.Robinson()
    lonlat_xy, triangulation = map_coordinates(sp)
    titles = list(fields)
    ncols = min(ncols, len(titles))
    nrows = int(np.ceil(len(titles) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_width * ncols, 0.55 * panel_width * nrows),
                             subplot_kw={"projection": projection}, squeeze=False)

    def pick(option, title):
        return option.get(title) if isinstance(option, dict) else option

    data_crs = ccrs.PlateCarree()
    markers = ["o", "s", "^", "v", "D"]
    for ax, title in zip(axes.ravel(), titles):
        ax.set_global()
        values = _values(fields[title])
        im = ax.tripcolor(triangulation, values, shading="flat", transform=data_crs,
                          cmap=pick(cmap, title), vmin=pick(vmin, title), vmax=pick(vmax, title))
        fig.colorbar(im, ax=ax, shrink=0.7, orientation="horizontal", pad=0.04)
        for k, (label, nodes) in enumerate((points or {}).items()):
            nodes = np.asarray(nodes, dtype=int)
            ax.scatter(lonlat_xy[nodes, 0], lonlat_xy[nodes, 1], s=10, marker=markers[k % len(markers)],
                       transform=data_crs, label=label, zorder=5)
        if points:
            ax.legend(loc="lower left", fontsize=8)
        if coastlines:
            ax.coastlines(linewidth=0.5)
        if gridlines:
            ax.gridlines(linewidth=0.3, color="grey", alpha=0.5)
        ax.set_title(title)
    for ax in axes.ravel()[len(titles):]:
        ax.set_visible(False)
    return fig, axes


def surface_to_pyvista(sp, fields=None, exaggeration=0.0):
    """The surface mesh as a ``pyvista.PolyData`` with nodal fields attached.

    Parameters
    ----------
    sp : uwsp.Quagmire
    fields : dict, optional
        ``{name: MeshVariable or nodal array}`` stored as point data.
    exaggeration : float
        Lift each node by ``exaggeration * h`` (along the radius on a surface
        in 3-D, along z on a flat mesh) so the relief is visible. With heights
        in units of the radius, 0 draws the true, almost perfect sphere.
    """
    import pyvista as pv

    coords = np.asarray(sp.topography.coords, dtype=float)
    h = _values(sp.topography)
    if coords.shape[1] == 2:
        points = np.column_stack([coords, exaggeration * h])
    else:
        unit = coords / np.linalg.norm(coords, axis=1)[:, None]
        points = coords + exaggeration * h[:, None] * unit

    cells = np.asarray(sp.simplices, dtype=np.int64)
    faces = np.column_stack([np.full(len(cells), cells.shape[1]), cells]).ravel()
    surface = pv.PolyData(points, faces)
    for name, field in (fields or {}).items():
        surface.point_data[name] = _values(field)
    return surface


def plot_globe(sp, field, title=None, cmap="gist_earth", clim=None, exaggeration=0.0,
               show_edges=False, smooth_shading=True, nan_color="lightgray", nan_opacity=1.0,
               plotter=None, **add_mesh):
    """Draw one nodal field on the surface in 3-D with pyvista.

    Smooth (Gouraud) shading with normals computed from the triangles gives the
    smooth sphere; ``show_edges=True`` draws the mesh lines instead, which at
    full-globe zoom merge into a noisy pattern.

    Parameters
    ----------
    field : MeshVariable or nodal array
        ``NaN`` values are drawn in ``nan_color`` (with ``nan_opacity``),
        e.g. to grey out the sea on a river map.
    exaggeration : float
        Vertical exaggeration of the topography, see :func:`surface_to_pyvista`.
    plotter : pyvista.Plotter, optional
        Draw into an existing plotter (e.g. a subplot); otherwise a new one.

    Returns
    -------
    pyvista.Plotter
        Call ``.show()`` on it.
    """
    import pyvista as pv

    surface = surface_to_pyvista(sp, {"value": field}, exaggeration=exaggeration)
    if smooth_shading:
        surface = surface.compute_normals(cell_normals=False, split_vertices=False)

    pl = plotter if plotter is not None else pv.Plotter()
    pl.add_mesh(surface, scalars="value", cmap=cmap, clim=clim, show_edges=show_edges,
                smooth_shading=smooth_shading, nan_color=nan_color, nan_opacity=nan_opacity,
                scalar_bar_args={"title": title or "", "fmt": "%.3g"}, **add_mesh)
    if title:
        pl.add_text(title, font_size=10)
    return pl


def to_points(sp, field, points):
    """Nodal values of ``field`` at the input ``points`` of a point-cloud mesh.

    The meshes from :func:`uwsp.mesh_from_points` do not keep the input point
    order (and are distributed in parallel). This gathers the nodal values of
    ``field`` from every rank and returns the value of the node each of
    ``points`` sits on, so results can be put back on the raster the points
    came from, as the Quagmire worked examples do with ``img[point_mask] = values``.

    Parameters
    ----------
    sp : Quagmire
    field : MeshVariable or numpy.ndarray
        A P1 scalar variable, or an array over the local dofs of one.
    points : numpy.ndarray, shape (n, cdim)
        Coordinates (the same frame as the mesh: e.g. ``np.c_[x, y]`` or
        :func:`uwsp.lonlat_to_xyz` output).

    Returns
    -------
    numpy.ndarray, shape (n,)
    """
    import underworld3 as uw
    from scipy.spatial import cKDTree

    values = np.asarray(field.array[:, 0, 0] if hasattr(field, "array") else field, dtype=float)
    coords = np.asarray(sp.topography.coords_nd)
    if uw.mpi.size > 1:
        comm = uw.mpi.comm
        coords = np.vstack(comm.allgather(coords))
        values = np.concatenate(comm.allgather(values))
    return values[cKDTree(coords).query(np.asarray(points, dtype=float))[1]]


def global_descending(values):
    """Rank values held on every rank together, largest first.

    Quagmire's worked examples sort the outflow points by catchment area with
    ``np.argsort``, which in parallel only orders each rank's own points. This
    orders them over the whole mesh.

    Parameters
    ----------
    values : numpy.ndarray, shape (n,)
        This rank's values (e.g. the drainage area at its outflow points).

    Returns
    -------
    position : numpy.ndarray of int, shape (n,)
        Place of each local value in the global descending order (0 = largest).
    ordered : numpy.ndarray
        All values from every rank, largest first (the same on every rank).
    """
    import underworld3 as uw

    values = np.asarray(values, dtype=float).ravel()
    pieces = uw.mpi.comm.allgather(values) if uw.mpi.size > 1 else [values]
    everything = np.concatenate(pieces)
    order = np.argsort(-everything, kind="stable")
    place = np.empty(order.size, dtype=np.int64)
    place[order] = np.arange(order.size)
    offset = sum(len(p) for p in pieces[:uw.mpi.rank])
    return place[offset:offset + values.size], everything[order]
