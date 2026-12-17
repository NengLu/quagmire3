"""1. Build the surface: meshes from points, spherical meshes, DEM data on the nodes.

* ``mesh.meshing`` — :func:`lonlat_to_xyz`, :func:`interpolate_points`, and deprecated
  aliases of underworld3's mesh helpers (:func:`mesh_from_points` is
  ``underworld3.meshing.DelaunayMesh``, ...). ``OUTFLOW`` is the name of the boundary
  that point-cloud meshes put on their outflow nodes.
* ``mesh.dem`` — :func:`read_geotiff`, :func:`write_geotiff`, :func:`sample_global_raster`,
  :func:`lonlat`.
"""

from .meshing import (OUTFLOW, extract_surface, write_surface_timestep, fix_manifold_xdmf, mesh_from_points,
                      mesh_from_spherical_points, lonlat_to_xyz, interpolate_points, load_surface_mesh,
                      read_surface_field, icosahedral_points)
from .dem import sample_global_raster, lonlat, read_geotiff, write_geotiff

__all__ = ["OUTFLOW", "extract_surface", "write_surface_timestep", "fix_manifold_xdmf", "mesh_from_points",
           "mesh_from_spherical_points", "lonlat_to_xyz", "interpolate_points", "load_surface_mesh",
           "read_surface_field", "icosahedral_points", "sample_global_raster", "lonlat", "read_geotiff",
           "write_geotiff"]
