r"""Staggered coupling of a uw3 tectonic model with a surface-process model.

One coupling interval (``every`` tectonic steps of total length Δt):

1. After each tectonic step, the velocity is sampled at the SP nodes
   (``node_positions``: the surface in the tectonic model's coordinates) and
   the displacement is accumulated, so the interval uses the mean velocity
   :math:`\bar v = \sum v\,\delta t / \Delta t`.
2. The surface model moves its topography: tangential advection with
   :math:`\bar v_h` (semi-Lagrangian) and uplift :math:`\bar v\cdot\hat n\,\Delta t`.
3. The surface model runs its surface processes over Δt.
4. The tectonic model receives the new surface:

   * ``feedback="sticky_air"``: particles of rock above the surface become air
     (erosion), air below it becomes sediment (deposition), as in
     UWGeodynamics. The mesh does not move.
   * ``feedback="ale"``: the top of the mesh is moved to the surface and the
     nodes below are stretched along z (box) or the radius (sphere); the
     horizontal / angular positions never change, so the S -> T interpolation
     is built once. With ALE the tectonic motion of the surface (step 2) is
     applied after every tectonic step, so the free surface follows the flow;
     the surface processes still run every ``every`` steps.

The surface model owns the topography; the tectonic model only receives it.
All exchanges are collective and partition-independent (see
:mod:`uwsp.coupling.transfer`). ``velocity`` can be a uw3 vector MeshVariable
or expression (sampled with ``uw.function.global_evaluate``) or a Python
callable ``f(points) -> (n, cdim)`` for prescribed kinematics (tests).
"""

import numpy as np

import underworld3 as uw

from .transfer import SurfaceInterpolator, unit_vectors


def _allsum(value):
    return uw.mpi.comm.allreduce(value) if uw.mpi.size > 1 else value


def _allmin(value):
    from mpi4py import MPI
    return uw.mpi.comm.allreduce(value, op=MPI.MIN) if uw.mpi.size > 1 else value


def _allmax(value):
    from mpi4py import MPI
    return uw.mpi.comm.allreduce(value, op=MPI.MAX) if uw.mpi.size > 1 else value


class TectonicSurfaceCoupler:
    r"""Couple a uw3 mesh (tectonics) with a :class:`~uwsp.coupling.SurfaceModel`.

    Parameters
    ----------
    mesh : uw3 Mesh
        The tectonic mesh (3-D box or spherical shell).
    velocity : MeshVariable, sympy vector, or callable
        The tectonic velocity.
    surface : SurfaceModel
        The surface-process model (e.g. :class:`~uwsp.coupling.UwspSurface`).
    feedback : "sticky_air" | "ale"
    every : int
        Tectonic steps per coupling interval.
    swarm, material : uw3 Swarm and its material index variable (sticky air)
    air_index : int or sequence of int
        Material indices that count as air; the first one is used for eroded rock.
    sediment_index : int
        Material index given to deposited sediment.
    bottom : float, optional (ALE)
        The fixed bottom of the mesh: the minimum z (box) or the inner radius
        (sphere). Default: from the mesh.
    sample_inset : float
        Velocity is sampled this fraction of the mesh size below the surface,
        so points on the top boundary are inside the mesh.
    zero_net_flux : bool
        Remove the area-mean normal velocity at the SP nodes. A material surface
        over a closed, incompressible interior has no net flux; a coarse Stokes
        solution (weak mass conservation, e.g. across a large viscosity jump)
        can have one, which would lift or sink the whole surface. The amount
        removed is reported as ``mean_uplift_removed``.
    """

    def __init__(self, mesh, velocity, surface, feedback="sticky_air", every=1, swarm=None,
                 material=None, air_index=None, sediment_index=None, bottom=None,
                 sample_inset=1.0e-6, sync_initial=True, zero_net_flux=False):
        if feedback not in ("sticky_air", "ale"):
            raise ValueError(f"feedback must be 'sticky_air' or 'ale', got {feedback!r}")
        self.mesh = mesh
        self.velocity = velocity
        self.surface = surface
        self.geometry = surface.geometry
        self.feedback = feedback
        self.every = max(1, int(every))
        self.swarm = swarm
        self.material = material
        if feedback == "sticky_air":
            if swarm is None or material is None or air_index is None or sediment_index is None:
                raise ValueError("sticky_air feedback needs swarm, material, air_index and sediment_index")
        self.air_index = [int(a) for a in np.atleast_1d(air_index)] if air_index is not None else []
        self.sediment_index = sediment_index
        self.zero_net_flux = zero_net_flux
        self.time = 0.0
        self.steps = 0
        self.history = []

        coords = np.asarray(mesh.X.coords)
        size = max(_allmax(float(np.abs(coords).max()) if coords.size else 0.0), 1.0e-30)
        self._inset = sample_inset * size
        self._reset_interval()

        if feedback == "ale":
            self._x0 = np.array(coords, copy=True)
            if self.geometry == "box":
                zmin = _allmin(float(coords[:, 2].min()) if coords.size else np.inf)
                ztop = _allmax(float(coords[:, 2].max()) if coords.size else -np.inf)
                self.bottom = zmin if bottom is None else bottom
                self._top0 = ztop
                self._s = (self._x0[:, 2] - self.bottom) / (self._top0 - self.bottom)
                query = self._x0[:, :2]
            else:
                r = np.linalg.norm(coords, axis=1)
                rmin = _allmin(float(r.min()) if r.size else np.inf)
                rmax = _allmax(float(r.max()) if r.size else -np.inf)
                self.bottom = rmin if bottom is None else bottom
                self._top0 = rmax
                self._r0 = r
                self._s = (r - self.bottom) / (self._top0 - self.bottom)
                query = coords
            # horizontal (angular) node positions never change: one interpolator for the run
            self._ale_interp = SurfaceInterpolator(surface.sp, query, self.geometry,
                                                   locator=surface._locator)
            if sync_initial:
                self.update_mesh()
        elif sync_initial:
            self.update_materials()

    # ------------------------------------------------------------ sampling

    def _reset_interval(self):
        self._displacement = None
        self._elapsed = 0.0
        self._count = 0

    def sample_points(self):
        """SP nodes as points of the tectonic model, moved slightly into the mesh."""
        points = np.asarray(self.surface.node_positions(), dtype=float)
        if self.geometry == "box":
            points = points.copy()
            points[:, 2] -= self._inset
        else:
            points = points * (1.0 - self._inset / max(self.surface.radius, 1.0e-30))
        return points

    def sample_velocity(self, points):
        if callable(self.velocity) and not hasattr(self.velocity, "sym") \
                and not hasattr(self.velocity, "free_symbols"):
            v = np.asarray(self.velocity(points), dtype=float)
        else:
            expr = self.velocity.sym if hasattr(self.velocity, "sym") else self.velocity
            v = np.asarray(uw.function.global_evaluate(expr, points), dtype=float)
        return v.reshape(points.shape[0], -1)

    # ------------------------------------------------------------ the step

    def step(self, dt):
        """Call once after every tectonic step of length ``dt`` (collective)."""
        surface = self.surface
        v = self.sample_velocity(self.sample_points())
        self.time += dt
        self.steps += 1
        info = {"time": self.time, "step": self.steps, "coupled": False}
        if self.zero_net_flux:
            v, removed = self._remove_net_flux(v)
            info["mean_uplift_removed"] = removed

        if self.feedback == "ale":
            # the free surface follows the flow every step ...
            v_h, up = surface.split_velocity(v)
            surface.move(v_h, up, dt)
            self._elapsed += dt
            self._count += 1
            if self._count >= self.every:
                dh = surface.erode(self._elapsed)          # ... the surface processes every `every` steps
                info.update(self._record(dh))
                self._reset_interval()
            self.update_mesh(dt=dt)
            return info

        if self._displacement is None:
            self._displacement = np.zeros_like(v)
        self._displacement += v * dt
        self._elapsed += dt
        self._count += 1
        if self._count < self.every:
            return info
        mean_v = self._displacement / self._elapsed
        v_h, up = surface.split_velocity(mean_v)
        surface.move(v_h, up, self._elapsed)
        dh = surface.erode(self._elapsed)
        info.update(self._record(dh))
        swaps = self.update_materials()
        info.update(swaps)
        self.history[-1].update(swaps)
        self._reset_interval()
        return info

    def _remove_net_flux(self, v):
        _, up = self.surface.split_velocity(v)
        area = self.surface.node_area()
        mean = _allsum(float(np.sum(up * area))) / max(_allsum(float(np.sum(area))), 1.0e-300)
        if self.geometry == "sphere":
            normal = self.surface.unit_vectors()
        else:
            normal = np.zeros_like(v)
            normal[:, 2] = 1.0
        return v - mean * normal, mean

    def _record(self, dh):
        budget = dict(getattr(self.surface, "last_budget", {}))
        budget.update({"coupled": True, "time": self.time,
                       "max_abs_dh": _allmax(float(np.abs(dh).max()) if np.size(dh) else 0.0)})
        self.history.append(budget)
        return budget

    # ------------------------------------------------------------ feedback

    def surface_height(self, points, interpolator=None):
        """Elevation of the surface model at tectonic points (collective). Returns (h, interpolator)."""
        return self.surface.elevation_at(points, interpolator=interpolator)

    def update_materials(self):
        """Sticky air: rock above the surface -> air, air below it -> sediment (collective)."""
        if self.feedback != "sticky_air":
            return {}
        points = np.asarray(self.swarm.coords, dtype=float)
        h, interp = self.surface_height(points)
        if self.geometry == "box":
            height = points[:, 2] if points.size else np.zeros(0)
        else:
            height = (np.linalg.norm(points, axis=1) - self.surface.radius) if points.size else np.zeros(0)
        inside = ~interp.outside if np.size(interp.outside) else np.zeros(0, dtype=bool)
        mat = np.array(self.material.array[:, 0, 0]) if points.size else np.zeros(0)
        is_air = np.isin(np.rint(mat).astype(int), self.air_index)
        eroded = inside & ~is_air & (height > h)
        deposited = inside & is_air & (height <= h)
        if points.size:
            mat[eroded] = self.air_index[0]
            mat[deposited] = self.sediment_index
            self.material.array[:, 0, 0] = mat
        return {"particles_eroded": _allsum(int(eroded.sum())),
                "particles_deposited": _allsum(int(deposited.sum()))}

    def update_surface_field(self, variable):
        """Write the SP surface height onto a P1 scalar MeshVariable of the tectonic mesh (collective).

        Each node gets the elevation of the surface above (box) or beyond (sphere)
        it: a smooth description of where the surface is, e.g. for a level-set
        density ``rock = (1 - tanh((r - R0 - h) / w)) / 2`` that does not depend
        on particle noise. The interpolator is cached (node positions are fixed
        unless the mesh moves).
        """
        coords = np.asarray(variable.coords)
        cache = getattr(self, "_field_interp", {})
        key = id(variable)
        if key not in cache or cache[key][0] != coords.shape[0] or self.feedback == "ale":
            cache[key] = (coords.shape[0], SurfaceInterpolator(self.surface.sp, coords, self.geometry,
                                                               locator=self.surface._locator))
            self._field_interp = cache
        h = cache[key][1].apply(self.surface._h_graph())
        variable.array[:, 0, 0] = h
        return h

    def update_mesh(self, dt=None):
        """ALE: move the top of the mesh to the surface and stretch the nodes below it (collective)."""
        if self.feedback != "ale":
            return
        h = self._ale_interp.apply(self.surface._h_graph())
        new = np.array(self._x0, copy=True)
        if self.geometry == "box":
            new[:, 2] = self.bottom + self._s * (h - self.bottom)
        else:
            radius = self.bottom + self._s * (self.surface.radius + h - self.bottom)
            new = unit_vectors(self._x0) * radius[:, None]
        self.mesh.deform(new)
        if self.swarm is not None:
            self.swarm.migrate()

    # ------------------------------------------------------------ diagnostics

    def mesh_volume(self):
        """Volume of the tectonic mesh (for the ALE volume balance)."""
        if not self.mesh.vars:          # PETSc integrates only on a mesh with a field
            self._volume_field = uw.discretisation.MeshVariable("_coupler_one", self.mesh, 1, degree=1)
        return float(uw.maths.Integral(self.mesh, 1.0).evaluate())
