"""Deprecated: the coupling of uw3 tectonics with surface processes is now
:mod:`underworld3.coupling.surface`.

These names forward to it and warn:

* ``TectonicSurfaceCoupler`` is ``SurfaceCoupler`` with a ``StickyAir`` or ``ALE``
  feedback strategy, and its ``update_surface_field`` is the ``LevelSet`` strategy;
* ``UwspSurface`` is ``underworld3.coupling.surface.backends.quagmire3.Quagmire3Surface``,
  whose ``diffusivity`` is called ``kappa``;
* ``GoSPLSurface`` is ``backends.gospl.GosplSurface``; Badlands is not supported yet.

Nothing is imported until a name is used, so ``import quagmire3`` still works with an
underworld3 that has no surface coupling.
"""

import warnings

__all__ = ["SurfaceInterpolator", "unit_vectors", "SurfaceModel", "UwspSurface", "GoSPLSurface",
           "BadlandsSurface", "available_surface_models", "TectonicSurfaceCoupler"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from . import _aliases
    if name == "SurfaceModel":
        # a base class has no call to warn from
        warnings.warn("quagmire3.coupling.SurfaceModel is deprecated: use underworld3.coupling.surface.SurfaceModel",
                      DeprecationWarning, stacklevel=2)
    return getattr(_aliases, name)
