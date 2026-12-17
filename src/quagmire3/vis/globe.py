"""3-D views of a :class:`quagmire3.Quagmire` surface with pyvista: :func:`plot_globe`, :func:`surface_to_pyvista`."""

import numpy as np

from .maps import _values

__all__ = ["surface_to_pyvista", "plot_globe"]


def surface_to_pyvista(sp, fields=None, exaggeration=0.0):
    """The surface mesh as a ``pyvista.PolyData`` with nodal fields attached.

    Parameters
    ----------
    sp : quagmire3.Quagmire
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
