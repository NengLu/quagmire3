"""quagmire3.coupling's old names (formerly ``uwsp.coupling``) over :mod:`underworld3.coupling.surface`."""

import warnings

import numpy as np

import underworld3 as uw

try:
    from underworld3.coupling import surface as _surface
    from underworld3.coupling.surface import transfer as _transfer
    from underworld3.coupling.surface.backends import gospl as _gospl
    from underworld3.coupling.surface.backends import quagmire3 as _quagmire3
except ImportError as error:
    raise ImportError("quagmire3.coupling forwards to underworld3.coupling.surface, which this underworld3 "
                      "does not have: use an underworld3 with the surface coupling") from error

SurfaceModel = _surface.SurfaceModel


def _deprecated(old, new):
    warnings.warn(f"quagmire3.coupling.{old} is deprecated: use {new}", DeprecationWarning, stacklevel=3)


def unit_vectors(points):
    _deprecated("unit_vectors", "underworld3.coupling.surface.transfer.unit_vectors")
    return _transfer.unit_vectors(points)


class SurfaceInterpolator(_transfer.SurfaceInterpolator):
    """Values of ``sp``'s graph-local P1 fields at this rank's ``points`` (collective)."""

    def __init__(self, sp, points, geometry="box", locator=None):
        _deprecated("SurfaceInterpolator", "underworld3.coupling.surface.SurfaceInterpolator")
        if locator is None:
            locator = _transfer.SurfaceLocator(np.asarray(sp.coords), np.asarray(sp._cells), geometry)
        self.sp = sp
        super().__init__(locator, points)

    def apply_variable(self, variable):
        return self.apply(self.sp._graph_values(variable))


class UwspSurface(_quagmire3.Quagmire3Surface):
    """``underworld3.coupling.surface.backends.quagmire3.Quagmire3Surface`` under its old arguments.

    ``owned`` stays the graph-local index of the owned nodes, as before.
    """

    def __init__(self, sp, erosion=None, diffusivity=0.0, geometry="box", radius=None,
                 fixed_boundary=True, fill_pits="routing", max_substep=None, base_level=None,
                 diffusion_tolerance=1.0e-10, order=2):
        _deprecated("UwspSurface", "underworld3.coupling.surface.backends.quagmire3.Quagmire3Surface "
                                  "(kappa=diffusivity)")
        if base_level is not None and base_level != sp.base_level:
            raise ValueError("give the base level to the Quagmire: the surface uses sp.base_level")
        if geometry == "sphere" and radius is None:
            owned = np.asarray(sp.coords)[sp._owned]
            radius = uw.mpi.comm.allreduce(float(np.linalg.norm(owned, axis=1).sum())) \
                / max(uw.mpi.comm.allreduce(len(owned)), 1)
        super().__init__(sp, erosion, kappa=diffusivity, geometry=geometry, radius=radius,
                         fixed_boundary=fixed_boundary, fill_pits=fill_pits, max_substep=max_substep,
                         diffusion_tolerance=diffusion_tolerance, order=order)

    @property
    def owned(self):
        return self.sp._owned

    def move(self, v_h, uplift, dt, rebuild=True):
        # rebuild=False only skipped re-routing the rivers; the heights are the same
        return super().move(v_h, uplift, dt)

    def erode(self, dt):
        dh = super().erode(dt)
        # pits filled after the move now count in "filled"
        self.last_budget.setdefault("filled_after_move", 0.0)
        return dh


class GoSPLSurface(_gospl.GosplSurface):
    """``underworld3.coupling.surface.backends.gospl.GosplSurface``."""

    name = "goSPL"

    def __init__(self, *args, **kwargs):
        _deprecated("GoSPLSurface", "underworld3.coupling.surface.backends.gospl.GosplSurface")
        super().__init__(*args, **kwargs)

    @classmethod
    def available(cls):
        return _gospl.available()


class BadlandsSurface:
    """Badlands is not supported yet; it will come through :mod:`underworld3.coupling.surface`."""

    name = "Badlands"

    @classmethod
    def available(cls):
        return False, "Badlands is not supported yet"

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("Badlands is not supported yet: it will come through "
                                  "underworld3.coupling.surface")


def available_surface_models():
    """``{name: (available, version or reason)}`` under the old names."""
    _deprecated("available_surface_models", "underworld3.coupling.surface.available_backends")
    status = _surface.available_backends()
    return {"quagmire3": status["quagmire3"], "goSPL": status["gospl"], "Badlands": BadlandsSurface.available()}


class TectonicSurfaceCoupler(_surface.SurfaceCoupler):
    """``SurfaceCoupler`` with the ``StickyAir`` or ``ALE`` strategy named by ``feedback``."""

    def __init__(self, mesh, velocity, surface, feedback="sticky_air", every=1, swarm=None,
                 material=None, air_index=None, sediment_index=None, bottom=None,
                 sample_inset=1.0e-6, sync_initial=True, zero_net_flux=False):
        _deprecated("TectonicSurfaceCoupler", "underworld3.coupling.surface.SurfaceCoupler")
        if feedback == "sticky_air":
            if swarm is None or material is None or air_index is None or sediment_index is None:
                raise ValueError("sticky_air feedback needs swarm, material, air_index and sediment_index")
            strategy = _surface.StickyAir(swarm, material, air_index, sediment_index)
        elif feedback == "ale":
            strategy = _surface.ALE(bottom)
        else:
            raise ValueError(f"feedback must be 'sticky_air' or 'ale', got {feedback!r}")
        super().__init__(mesh, velocity, surface, feedback=strategy, every=every, sample_inset=sample_inset,
                         zero_net_flux=zero_net_flux, sync_initial=sync_initial)
        self._level_sets = {}

    def update_surface_field(self, variable):
        """Write the surface height above each node onto ``variable`` (collective); return it."""
        level_set = self._level_sets.get(id(variable))
        if level_set is None:
            level_set = self._level_sets[id(variable)] = _surface.LevelSet(variable)
            level_set.attach(self)
        level_set.update()
        return np.array(variable.array[:, 0, 0])
