r"""uwsp: Quagmire surface processes rebuilt on underworld3.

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
* :func:`interpolate_points` / :func:`lonlat_to_xyz` — data at scattered points onto mesh nodes.

Meshes of scattered points (``underworld3.meshing.DelaunayMesh``,
``SphericalDelaunayMesh``, ``icosahedral_points``), ``mesh.extract_surface`` and the
output of surface meshes are underworld3's; ``mesh_from_points``,
``mesh_from_spherical_points``, ``extract_surface``, ``write_surface_timestep``,
``fix_manifold_xdmf``, ``load_surface_mesh``, ``read_surface_field`` and
``icosahedral_points`` remain as deprecated aliases.

Hillslope diffusion uses :class:`underworld3.systems.Diffusion` on
``Quagmire.topography`` directly; see the examples.
"""

import underworld3 as _uw

# a development build reports version 0.0.0, so test for the feature instead
if not hasattr(_uw.discretisation, "MeshTopology"):
    raise ImportError(f"uwsp needs an underworld3 with mesh.topology (underworld3.discretisation.MeshTopology); "
                      f"the one at {_uw.__file__} has none: update underworld3")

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
from . import coupling  # noqa: E402  (deprecated aliases of underworld3.coupling.surface)
