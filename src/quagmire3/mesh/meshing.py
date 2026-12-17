"""Mesh helpers for surface-process models on underworld3 meshes.

Meshes of scattered points, surface extraction and the output of surface meshes
are underworld3's: the names that did them in quagmire3 are kept here as deprecated aliases.
"""

import os
import re
import warnings

import numpy as np

OUTFLOW = "Outflow"
"""Name of the boundary label that point-cloud meshes put on their ``bmask=False`` nodes.

:class:`quagmire3.Quagmire` uses this boundary as the outflow boundary by default
when the mesh defines it.
"""


def _deprecated(old, new):
    warnings.warn(f"quagmire3.{old} is deprecated: use {new}", DeprecationWarning, stacklevel=3)


def _boundary(bmask):
    """Quagmire's ``bmask`` (False on outflow points) as underworld3's ``on_boundary``."""
    return None if bmask is None else ~np.asarray(bmask, dtype=bool).reshape(-1)


def extract_surface(mesh, boundary):
    """Deprecated: ``mesh.extract_surface(boundary)``, which keeps the faces on a gmsh seam."""
    _deprecated("extract_surface", "mesh.extract_surface")
    return mesh.extract_surface(boundary)


def fix_manifold_xdmf(xdmf_file):
    """Deprecated: underworld3 writes the cell type of a surface mesh in 3-D, so there is nothing to repair.

    Returns False (the file is not changed).
    """
    _deprecated("fix_manifold_xdmf", "mesh.write_timestep, whose XDMF ParaView reads")
    return False


def write_surface_timestep(mesh, filename, index, outputPath="", meshVars=(), **kwargs):
    """Deprecated: :meth:`underworld3.discretisation.Mesh.write_timestep`."""
    _deprecated("write_surface_timestep", "mesh.write_timestep")
    mesh.write_timestep(filename, index=index, outputPath=outputPath, meshVars=list(meshVars), **kwargs)


def mesh_from_points(x, y, bmask=None, refinement=None, qdegree=2, verbose=False):
    """Deprecated: :func:`underworld3.meshing.DelaunayMesh`, its boundary named ``"Outflow"``.

    ``bmask`` is ``True`` on interior points, as in Quagmire: the
    ``on_boundary`` of underworld3 is its negation.
    """
    import underworld3 as uw
    _deprecated("mesh_from_points", 'underworld3.meshing.DelaunayMesh(x, y, on_boundary, boundary_name="Outflow")')
    return uw.meshing.DelaunayMesh(x, y, on_boundary=_boundary(bmask), boundary_name=OUTFLOW,
                                   refinement=refinement, qdegree=qdegree, verbose=verbose)


def lonlat_to_xyz(lon, lat, radius=1.0):
    """Cartesian coordinates of points given in degrees of longitude and latitude."""
    lon = np.radians(np.asarray(lon, float))
    lat = np.radians(np.asarray(lat, float))
    return radius * np.column_stack((np.cos(lat) * np.cos(lon),
                                     np.cos(lat) * np.sin(lon),
                                     np.sin(lat)))


def mesh_from_spherical_points(lons, lats, bmask=None, radius=1.0, refinement=None, qdegree=2, verbose=False):
    """Deprecated: :func:`underworld3.meshing.SphericalDelaunayMesh`, its boundary named ``"Outflow"``."""
    import underworld3 as uw
    _deprecated("mesh_from_spherical_points",
                'underworld3.meshing.SphericalDelaunayMesh(lons, lats, radius, on_boundary, boundary_name="Outflow")')
    return uw.meshing.SphericalDelaunayMesh(lons, lats, radius=radius, on_boundary=_boundary(bmask),
                                            boundary_name=OUTFLOW, refinement=refinement, qdegree=qdegree,
                                            verbose=verbose)


def interpolate_points(points, values, mesh_coords, method="nearest"):
    """Values given at scattered ``points`` sampled at mesh node coordinates.

    Use it to carry data defined on the input points of
    :func:`mesh_from_points` onto the (reordered, distributed, perhaps
    refined) mesh nodes. ``"nearest"`` returns the input value of the point
    each node sits on; ``"linear"`` interpolates in the Delaunay triangles
    (planar points only).
    """
    from scipy.spatial import cKDTree

    points = np.asarray(points, float)
    mesh_coords = np.asarray(mesh_coords, float)
    if method == "linear":
        from scipy.interpolate import LinearNDInterpolator
        out = LinearNDInterpolator(points, values)(mesh_coords)
        missing = np.isnan(out)
        if missing.any():
            out[missing] = np.asarray(values)[cKDTree(points).query(mesh_coords[missing])[1]]
        return out
    return np.asarray(values)[cKDTree(points).query(mesh_coords)[1]]


def load_surface_mesh(filename, outflow=None, qdegree=2, verbose=False):
    """Deprecated: ``underworld3.discretisation.Mesh(filename)``, which keeps the third coordinate and the labels.

    ``outflow`` is not needed: the ``Outflow`` label is read from the file.
    """
    import underworld3 as uw
    _deprecated("load_surface_mesh", "underworld3.discretisation.Mesh(filename)")
    if outflow is not None:
        warnings.warn("load_surface_mesh: outflow is ignored, the file holds the mesh's labels", stacklevel=2)
    return uw.discretisation.Mesh(filename, qdegree=qdegree, verbose=verbose)


def read_surface_field(variable, filename, data_name=None):
    """Deprecated: ``variable.read_timestep``, which reads a field on a surface mesh in 3-D.

    ``filename`` is the variable's file, ``<outputPath>/<name>.mesh.<data_name>.<index>.h5``.
    """
    _deprecated("read_surface_field", "variable.read_timestep(name, data_name, index, outputPath)")
    match = re.fullmatch(r"(.+)\.mesh\.(.+)\.(\d+)\.h5", os.path.basename(filename))
    if match is None:
        raise ValueError(f"{filename} is not a write_timestep variable file (<name>.mesh.<field>.<index>.h5)")
    name, saved, index = match.groups()
    variable.read_timestep(name, data_name or saved, int(index), outputPath=os.path.dirname(filename))
    return variable


def icosahedral_points(level, include_face_points=False, rotate=True):
    """Deprecated: :func:`underworld3.meshing.icosahedral_points`."""
    import underworld3 as uw
    _deprecated("icosahedral_points", "underworld3.meshing.icosahedral_points")
    return uw.meshing.icosahedral_points(level, include_face_points=include_face_points, rotate=rotate)
