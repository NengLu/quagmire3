"""1. Build the surface: meshes from points, spherical meshes, DEM data on the nodes.

* ``mesh.points`` — meshes through scattered points, in the plane and on a sphere
  (:func:`DelaunayMesh`, :func:`SphericalDelaunayMesh`), and :func:`icosahedral_points`.
* ``mesh.topology`` — the vertex graph of a mesh (:class:`MeshTopology`,
  :func:`mesh_topology`): cells, edges, boundary vertices, lumped areas, nodal gradients.
* ``mesh.meshing`` — :func:`lonlat_to_xyz`, :func:`interpolate_points`, and deprecated
  aliases (:func:`mesh_from_points` is :func:`DelaunayMesh`, ...). ``OUTFLOW`` is the
  name of the boundary that point-cloud meshes put on their outflow nodes.
* ``mesh.dem`` — :func:`read_geotiff`, :func:`write_geotiff`, :func:`sample_global_raster`,
  :func:`lonlat`.
"""

from .points import DelaunayMesh, SphericalDelaunayMesh, icosahedral_points
from .topology import MeshTopology, mesh_topology
from .meshing import (OUTFLOW, extract_surface, write_surface_timestep, fix_manifold_xdmf, mesh_from_points,
                      mesh_from_spherical_points, lonlat_to_xyz, interpolate_points, load_surface_mesh,
                      read_surface_field)
from .dem import sample_global_raster, lonlat, read_geotiff, write_geotiff

__all__ = ["DelaunayMesh", "SphericalDelaunayMesh", "icosahedral_points", "MeshTopology", "mesh_topology",
           "OUTFLOW", "extract_surface", "write_surface_timestep", "fix_manifold_xdmf", "mesh_from_points",
           "mesh_from_spherical_points", "lonlat_to_xyz", "interpolate_points", "load_surface_mesh",
           "read_surface_field", "sample_global_raster", "lonlat", "read_geotiff",
           "write_geotiff"]
