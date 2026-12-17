"""Maps of fields and river networks on a :class:`quagmire3.Quagmire` surface (serial).

Flat meshes are drawn in their own x, y coordinates. Surfaces embedded in 3-D
(``cdim=3``, e.g. ``SphericalManifold``) are drawn as a longitude-latitude map;
triangles that straddle the 180-degree meridian are left out. ``scale`` multiplies
map coordinates (e.g. ``1e-3`` for km).

* Fields: :func:`plot_fields` (several fields side by side), :func:`plot_global_fields`
  (cartopy), :func:`plot_map` (one field on an axis).
* Rivers: :func:`plot_channels`, :func:`plot_chi_map`, :func:`plot_ksn_map`, :func:`plot_basins`
  (of a :class:`quagmire3.analysis.RiverNetwork` / :class:`~quagmire3.analysis.Basins`).
* Helpers: :func:`map_coordinates`, :func:`to_points`, :func:`global_descending`.
"""

import numpy as np

__all__ = ["map_coordinates", "plot_fields", "plot_global_fields", "plot_map", "plot_channels",
           "plot_chi_map", "plot_ksn_map", "plot_basins", "to_points", "global_descending"]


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


def _ax(ax, figsize=(6, 5)):
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def _nodal(field):
    import underworld3 as uw
    if isinstance(field, uw.discretisation.MeshVariable):
        return np.asarray(field.array[:, 0, 0])
    return np.asarray(field)


def _triangulation(sp, scale):
    import matplotlib.tri as mtri
    xy, tri = map_coordinates(sp)
    if sp.topography.coords.shape[1] == 2 and scale != 1.0:
        tri = mtri.Triangulation(xy[:, 0] * scale, xy[:, 1] * scale, tri.triangles, mask=tri.mask)
    return tri


def _map_scale(sp, scale):
    return scale if sp.topography.coords.shape[1] == 2 else 1.0


def plot_fields(sp, fields, cmap="viridis", vmin=None, vmax=None, points=None,
                ncols=3, panel_size=5.0, shading="gouraud"):
    """Plot one or more nodal fields side by side with ``tripcolor``.

    Parameters
    ----------
    sp : quagmire3.Quagmire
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
    sp : quagmire3.Quagmire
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


def plot_map(sp, field, ax=None, cmap="terrain", vmin=None, vmax=None, scale=1.0, colorbar=True,
             title=None, label=None, alpha=1.0, shading="gouraud"):
    """A field on the surface (MeshVariable or nodal array in its row order)."""
    ax = _ax(ax)
    tri = _triangulation(sp, scale)
    values = _nodal(field)
    im = ax.tripcolor(tri, values, cmap=cmap, vmin=vmin, vmax=vmax, shading=shading, alpha=alpha)
    ax.set_aspect("equal")
    if colorbar:
        ax.figure.colorbar(im, ax=ax, shrink=0.8, label=label)
    if title:
        ax.set_title(title)
    return im


def plot_channels(network, values=None, ax=None, cmap="viridis", vmin=None, vmax=None, scale=1.0,
                  background=True, colorbar=True, label=None, title=None, size=(1.0, 12.0)):
    """Channel nodes over a grey topography, coloured by ``values`` (an array over all mesh nodes).

    Marker sizes grow with the Strahler order between ``size[0]`` and ``size[1]``.
    """
    ax = _ax(ax)
    sp = network.sp
    if background:
        plot_map(sp, sp.topography, ax=ax, cmap="Greys", scale=scale, colorbar=False, alpha=0.6)
    nodes = np.flatnonzero(network.is_channel)
    nodes = nodes[np.argsort(network.A_values[nodes])]           # big rivers on top
    s = _map_scale(sp, scale)
    order = network.order[nodes].astype(float)
    sizes = size[0] + (size[1] - size[0]) * (order - 1) / max(order.max() - 1, 1)
    if values is None:
        sc = ax.scatter(network.xy[nodes, 0] * s, network.xy[nodes, 1] * s, c="tab:blue", s=sizes,
                        linewidths=0)
    else:
        sc = ax.scatter(network.xy[nodes, 0] * s, network.xy[nodes, 1] * s, c=np.asarray(values)[nodes],
                        s=sizes, cmap=cmap, vmin=vmin, vmax=vmax, linewidths=0)
    ax.set_aspect("equal")
    if colorbar and values is not None:
        ax.figure.colorbar(sc, ax=ax, shrink=0.8, label=label)
    if title:
        ax.set_title(title)
    return sc


def plot_chi_map(network, ax=None, cmap="viridis", scale=1.0, **kwargs):
    r""":math:`\chi` on the channels."""
    return plot_channels(network, network.chi_values, ax=ax, cmap=cmap, scale=scale,
                         label=rf"$\chi$ ($\theta_{{ref}}$ = {network.theta_value:g})", **kwargs)


def plot_ksn_map(network, kind="regression", ax=None, cmap="RdYlBu_r", vmin=None, vmax=None,
                 scale=1.0, **kwargs):
    """:math:`k_{sn}` on the channels: ``"regression"`` (dz/dchi) or ``"local"`` (S A^theta)."""
    values = network.ksn_values if kind == "regression" else network.ksn_local_values
    channel = values[network.is_channel]
    if vmin is None:
        vmin = np.nanpercentile(channel, 2)
    if vmax is None:
        vmax = np.nanpercentile(channel, 98)
    return plot_channels(network, values, ax=ax, cmap=cmap, vmin=vmin, vmax=vmax, scale=scale,
                         label=r"$k_{sn}$" + (" (local)" if kind != "regression" else ""), **kwargs)


def plot_basins(basins, ax=None, scale=1.0, labels=True, cmap="tab20"):
    """The kept basins in colours (others grey), with their outlets and labels."""
    import matplotlib.pyplot as plt
    ax = _ax(ax)
    net = basins.network
    sp = net.sp
    s = _map_scale(sp, scale)
    colour = np.full(net.receiver.size, np.nan)
    for k, b in enumerate(basins.ids):
        colour[net.basin_values == b] = k % 20
    plot_map(sp, net.nodal(np.zeros(net.receiver.size)), ax=ax, cmap="Greys", vmin=0, vmax=1,
             scale=scale, colorbar=False, shading="flat")
    nodal = net.nodal(colour)
    tri = _triangulation(sp, scale)
    cell = nodal[tri.triangles]
    face = np.where(np.all(np.isfinite(cell), axis=1), cell[:, 0], np.nan)
    keep = np.isfinite(face)
    import matplotlib.tri as mtri
    sub = mtri.Triangulation(tri.x, tri.y, tri.triangles[keep])
    ax.tripcolor(sub, facecolors=face[keep], cmap=plt.get_cmap(cmap), vmin=0, vmax=19, alpha=0.8)
    plot_channels(net, ax=ax, scale=scale, background=False, colorbar=False, size=(0.3, 6.0))
    for k, b in enumerate(basins.ids):
        node, xy = basins.outlet(b)
        ax.plot(xy[0] * s, xy[1] * s, "kv", ms=5)
        if labels:
            nodes = basins.nodes(b)
            c = net.xy[nodes].mean(axis=0) * s
            ax.text(c[0], c[1], str(b), ha="center", va="center", fontsize=8, weight="bold")
    ax.set_aspect("equal")
    return ax


def to_points(sp, field, points):
    """Nodal values of ``field`` at the input ``points`` of a point-cloud mesh.

    The meshes from :func:`underworld3.meshing.DelaunayMesh` do not keep the input point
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
        :func:`quagmire3.mesh.lonlat_to_xyz` output).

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
