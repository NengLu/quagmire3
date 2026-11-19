"""Coupling of uw3 tectonic models with surface-process models.

* :class:`SurfaceInterpolator` — parallel interpolation of a surface field at arbitrary points.
* :class:`SurfaceModel` — the adapter interface; :class:`UwspSurface` (uwsp, complete),
  :class:`GoSPLSurface` and :class:`BadlandsSurface` (import checks only, for now).
* :class:`TectonicSurfaceCoupler` — staggered coupling of a uw3 Stokes model with a surface model,
  in a box or on a sphere, with sticky-air or ALE feedback.
"""

from .transfer import SurfaceInterpolator, unit_vectors
from .adapters import (SurfaceModel, UwspSurface, GoSPLSurface, BadlandsSurface,
                       available_surface_models)
from .coupler import TectonicSurfaceCoupler

__all__ = ["SurfaceInterpolator", "unit_vectors", "SurfaceModel", "UwspSurface", "GoSPLSurface",
           "BadlandsSurface", "available_surface_models", "TectonicSurfaceCoupler"]
