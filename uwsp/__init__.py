"""uwsp: Quagmire surface processes rebuilt on underworld3.

* :class:`Quagmire` — flow routing, upstream integrals, smoothing and pit
  filling on a 2D underworld3 mesh (no stripy).
* :class:`ErosionDeposition` — stream-power erosion / deposition of its topography.
* :class:`ErosionDepositionPrecipitation` — precipitation-dependent erosion
  :math:`\epsilon P^d (PA)^m S^n` with uplift and seasonal averaging (Husson et al. 2022, goSPL).
* :func:`ntriw` — vectorised replacement for ``quagmire._fortran.ntriw``.
* :func:`plot_fields` — quick matplotlib views of nodal fields;
  :func:`plot_global_fields` — cartopy maps of a spherical surface;
  :func:`plot_globe` / :func:`surface_to_pyvista` — 3-D views with pyvista.
* :func:`sample_global_raster` — sample a global DEM (e.g. ETOPO1) at the nodes.
* :func:`mesh_from_points` / :func:`mesh_from_spherical_points` — Delaunay meshes of
  scattered points (Quagmire's ``create_DMPlex_from_points``), outflow nodes from ``bmask``.
* :func:`extract_surface` — ``mesh.extract_surface`` without the seam hole on SphericalShell.
* :func:`write_surface_timestep` / :func:`fix_manifold_xdmf` — ParaView-readable output for surface meshes.

Hillslope diffusion uses :class:`underworld3.systems.Diffusion` on
``Quagmire.topography`` directly; see the examples.
"""

from .surfaceprocessing import SurfaceProcesses, Quagmire
from .erosion_deposition import ErosionDeposition
from .erosion_deposition_precipitation import ErosionDepositionPrecipitation
from ._topology import ntriw
from .plotting import (plot_fields, map_coordinates, plot_global_fields, surface_to_pyvista,
                       plot_globe, to_points, global_descending)
from .dem import sample_global_raster, lonlat, read_geotiff, write_geotiff
from .meshing import (extract_surface, write_surface_timestep, fix_manifold_xdmf, mesh_from_points,
                      mesh_from_spherical_points, lonlat_to_xyz, interpolate_points, load_surface_mesh,
                      read_surface_field, icosahedral_points)

__all__ = ["SurfaceProcesses", "Quagmire", "ErosionDeposition", "ErosionDepositionPrecipitation", "ntriw", "plot_fields", "map_coordinates",
           "plot_global_fields", "sample_global_raster", "lonlat", "read_geotiff", "write_geotiff", "surface_to_pyvista", "plot_globe", "to_points", "global_descending",
           "extract_surface", "write_surface_timestep", "fix_manifold_xdmf", "mesh_from_points",
           "mesh_from_spherical_points", "lonlat_to_xyz", "interpolate_points", "load_surface_mesh", "read_surface_field",
           "icosahedral_points"]
from . import coupling  # noqa: E402  (tectonics <-> surface processes)
