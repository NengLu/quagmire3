r"""quagmire3: Quagmire surface processes on underworld3.

The package follows the steps of a model:

0. ``quagmire3.units`` — physical units: every dimensional argument takes a plain number
   (model units) or a quantity (``uw.quantity(1, "mm/yr")``); :func:`to_physical` turns
   model values back into quantities.
1. ``quagmire3.mesh`` — build the surface: meshes from points (``DelaunayMesh``,
   ``SphericalDelaunayMesh``), icosahedral points, the vertex graph of a mesh
   (``MeshTopology``), ``lonlat_to_xyz``, ``interpolate_points``; GeoTIFF reading and
   writing, global DEM sampling (``mesh.dem``).
2. ``quagmire3.flow`` — the rivers the models run on: :class:`Quagmire` (flow
   routing, upstream integrals, pit filling, catchments, smoothing), its exact
   flow-order block solve and node-graph helpers (:func:`ntriw`).
3. ``quagmire3.systems`` — surface-process equations: ``systems.fluvial``
   (:class:`ErosionDeposition`, :class:`ErosionDepositionPrecipitation`) and
   ``systems.hillslope`` (:class:`HillslopeDiffusion`).
4. ``quagmire3.coupling`` — coupling with uw3 tectonics: deprecated aliases of
   :mod:`underworld3.coupling.lem`.
5. ``quagmire3.analysis`` — geomorphic analysis of a surface or saved run
   (:class:`ModelOutput`, :class:`RiverNetwork`, :class:`Basins`,
   :class:`SedimentBudget`); ``quagmire3.vis`` — all figures (maps, profiles, globe).

The main names are also here at the top: ``quagmire3.Quagmire``,
``quagmire3.ErosionDepositionPrecipitation``, ``quagmire3.RiverNetwork``,
``quagmire3.plot_fields``, ...

``quagmire3.view(x)`` shows the documentation of any of them, with the maths typeset in a
notebook; on a model object (``sp.view()``, ``hill.view()``, ``network.view()``) it shows
what that object is: its equations, inputs and settings, as underworld3's ``view()`` does.

This package was called ``uwsp`` until 2026-12-17; the old name is gone, use ``import quagmire3``.
"""

import underworld3 as _uw

# a development build reports version 0.0.0, so test for the feature instead
try:
    import underworld3.utilities._plex_topology  # noqa: F401
except ImportError as _error:
    raise ImportError(f"quagmire3 needs an underworld3 with underworld3.utilities._plex_topology; "
                      f"the one at {_uw.__file__} has none: update underworld3") from _error

from . import units  # noqa: E402
from .units import to_model, to_physical, model_scale, erodibility_units  # noqa: E402
from . import mesh, flow, systems, analysis, vis, coupling  # noqa: E402
from .mesh import *  # noqa: E402,F401,F403
from .flow import Quagmire, ntriw  # noqa: E402
from .systems import *  # noqa: E402,F401,F403
from .analysis import *  # noqa: E402,F401,F403
from .vis import *  # noqa: E402,F401,F403
from ._view import view  # noqa: E402

__version__ = "0.2.0"

__all__ = (["mesh", "flow", "systems", "coupling", "analysis", "vis", "units", "Quagmire", "ntriw", "view",
            "to_model", "to_physical", "model_scale", "erodibility_units"]
           + mesh.__all__ + systems.__all__ + analysis.__all__ + vis.__all__)
