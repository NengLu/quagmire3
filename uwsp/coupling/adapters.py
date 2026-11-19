r"""Surface-process models behind one interface.

The coupler (:class:`uwsp.coupling.TectonicSurfaceCoupler`) talks to a surface
model only through :class:`SurfaceModel`:

* :meth:`~SurfaceModel.node_positions` — where the tectonic velocity is sampled
  (owned SP nodes, in the coordinates of the tectonic model);
* :meth:`~SurfaceModel.move` — the tectonic part of a coupling interval:
  horizontal (tangential) advection of the topography and uplift;
* :meth:`~SurfaceModel.erode` — the surface processes over an interval; returns
  :math:`\Delta h_{SP}`, the elevation change they caused (no uplift, no
  advection);
* :meth:`~SurfaceModel.elevation_at` — the topography at arbitrary points (the
  S -> T transfer), via :class:`~uwsp.coupling.SurfaceInterpolator`.

:class:`UwspSurface` implements it with the uw3 port of Quagmire. The goSPL
and Badlands adapters only check that the package can be imported for now; the
methods raise ``NotImplementedError`` and say what they will need to do.

Conventions: in a ``"box"`` the elevation ``h`` is the absolute z of the
surface (same units as the tectonic mesh) and "vertical" is z; on a
``"sphere"`` ``h`` is the height above the reference radius ``radius`` and
"vertical" is radial.
"""

import importlib

import numpy as np
from petsc4py import PETSc

import underworld3 as uw

from .transfer import SurfaceInterpolator, _LocalLocator, unit_vectors


def _allsum(value):
    return uw.mpi.comm.allreduce(value) if uw.mpi.size > 1 else value


def _allmax(value):
    from mpi4py import MPI
    return uw.mpi.comm.allreduce(value, op=MPI.MAX) if uw.mpi.size > 1 else value


class SurfaceModel:
    """Interface of a surface-process model for :class:`TectonicSurfaceCoupler`."""

    geometry = "box"
    radius = None
    #: True if the code advects its topography itself (then the coupler must not)
    advects = False

    def node_positions(self):
        """Owned SP nodes as points of the tectonic model: (x, y, h) in a box, (radius + h) r̂ on a sphere."""
        raise NotImplementedError

    def elevation(self):
        """Owned nodal elevations."""
        raise NotImplementedError

    def move(self, v_h, uplift, dt):
        """Advect the topography with the tangential velocity ``v_h`` and add ``uplift * dt`` (owned nodes)."""
        raise NotImplementedError

    def erode(self, dt):
        """Surface processes over ``dt``; returns Δh_SP at the owned nodes."""
        raise NotImplementedError

    def elevation_at(self, points, interpolator=None):
        """Elevation at arbitrary points of this rank (collective). Returns (h, interpolator)."""
        raise NotImplementedError

    def deposits(self):
        """Optional: thickness and age of the deposits of the last interval."""
        return None


# --------------------------------------------------------------------------- uwsp


class UwspSurface(SurfaceModel):
    r"""A :class:`uwsp.Quagmire` surface as the surface-process model of the coupling.

    Parameters
    ----------
    sp : uwsp.Quagmire
        The surface: a 2-D mesh in (x, y) for ``geometry="box"``, a sphere of
        radius ``radius`` (cdim 3) for ``geometry="sphere"``. Its ``topography``
        holds the elevation (see the module conventions).
    erosion : ErosionDepositionPrecipitation or ErosionDeposition, optional
        The fluvial model on ``sp``; ``None`` switches fluvial erosion off. Its
        own ``uplift`` must be zero: the coupler supplies the uplift.
    diffusivity : float, optional
        Hillslope diffusivity κ (``uw.systems.Diffusion`` on ``sp.topography``).
    geometry : "box" | "sphere"
    radius : float
        Reference radius of the sphere (the radius of the SP mesh).
    fixed_boundary : bool
        Keep the elevation of the outflow (boundary) nodes fixed: no uplift,
        no advection, no diffusion there (a base level).
    fill_pits : False | "routing" | "surface"
        How closed depressions are treated (uwsp swamp fill).

        * ``"routing"`` (default): pits are filled on the surface the rivers
          see (flow routing and slopes), but the topography itself only changes
          by erosion and deposition. Water crosses a lake on the filled surface;
          the lake floor rises only by deposition, and never above the water
          level. Mass is conserved: the volume change equals deposited − eroded.
        * ``"surface"`` (or ``True``): the topography itself is filled after
          every tectonic move and every sub-step (lakes are filled instantly).
          The volume added is reported as ``filled`` / ``filled_after_move``.
        * ``False``: no filling; the explicit stream-power update then keeps
          deepening pits, which can run away.
    diffusion_tolerance : float
        Solver tolerance of the hillslope diffusion (tight, so that results do
        not depend on the number of ranks beyond round-off).
    order : 1 | 2
        Departure points of the semi-Lagrangian advection: 1 uses the velocity
        at the node, 2 (default) the velocity at the mid-point of the trajectory.
    max_substep : float, optional
        Largest sub-step of the surface processes; default: the stability
        estimate of ``erosion`` (half of ``estimate_dt``, re-evaluated every sub-step),
        or the whole interval.
    """

    advects = False

    def __init__(self, sp, erosion=None, diffusivity=0.0, geometry="box", radius=None,
                 fixed_boundary=True, fill_pits="routing", max_substep=None, base_level=None,
                 diffusion_tolerance=1.0e-10, order=2):
        if geometry not in ("box", "sphere"):
            raise ValueError(f"geometry must be 'box' or 'sphere', got {geometry!r}")
        self.sp = sp
        self.erosion = erosion
        self.geometry = geometry
        cdim = np.asarray(sp.coords).shape[1]
        if geometry == "sphere":
            if cdim != 3:
                raise ValueError("a spherical surface needs a cdim=3 surface mesh")
            if radius is None:
                owned = np.asarray(sp.coords)[sp._owned]
                local = float(np.linalg.norm(owned, axis=1).mean()) if owned.size else 0.0
                radius = _allsum(local * owned.shape[0]) / max(_allsum(owned.shape[0]), 1)
        self.radius = radius
        self.fixed_boundary = fixed_boundary
        self.order = int(order)
        if fill_pits is True:
            fill_pits = "surface"
        if fill_pits not in (False, None, "routing", "surface"):
            raise ValueError(f"fill_pits must be False, 'routing' or 'surface', got {fill_pits!r}")
        self.fill_pits = fill_pits or False
        self.max_substep = max_substep
        self.base_level = base_level if base_level is not None else sp.base_level
        if erosion is not None and hasattr(erosion, "uplift"):
            u = erosion.uplift
            if np.isscalar(u) and u != 0.0:
                raise ValueError("set the erosion model's uplift to 0: the coupler applies the uplift")

        self.diffusivity = float(diffusivity)
        self.hillslope = None
        if self.diffusivity > 0.0:
            self.hillslope = uw.systems.Diffusion(sp.mesh, sp.topography, theta=0.5)
            self.hillslope.constitutive_model = uw.constitutive_models.DiffusionModel
            self.hillslope.constitutive_model.Parameters.diffusivity = self.diffusivity
            # tight tolerance: the partitioned preconditioner then changes the answer by round-off only
            self.hillslope.tolerance = diffusion_tolerance
            # fixed base level: Dirichlet values on the outflow boundary (from a copy of h)
            self._h_base = None
            names = [b.name for b in sp.mesh.boundaries]
            if fixed_boundary:
                if sp._outflow_boundaries is not None:
                    labels = list(sp._outflow_boundaries)
                elif "Outflow" in names:
                    labels = ["Outflow"]
                elif "All_Boundaries" in names:
                    labels = ["All_Boundaries"]
                else:
                    labels = []
                if labels:
                    self._h_base = uw.discretisation.MeshVariable(
                        f"h_base_{id(self) % 100000}", sp.mesh, 1, degree=1)
                    for label in labels:
                        self.hillslope.add_dirichlet_bc([self._h_base.sym[0]], label)

        self._locator = _LocalLocator(sp, geometry)
        # boundary (outflow) nodes: graph-local mask, True on interior nodes
        self._interior = np.asarray(sp._boundary_mask, dtype=bool).copy()
        self.time = 0.0
        self.filled_after_move = 0.0       # volume added by pit filling after the tectonic moves
        self.last_budget = {}
        self._advection_interpolator = None

    # ------------------------------------------------------------ helpers

    @property
    def owned(self):
        return self.sp._owned

    def _h_graph(self):
        return self.sp._graph_values(self.sp.topography)

    def _set_h_graph(self, h_graph, rebuild=True):
        sp = self.sp
        h_graph = sp._sync(np.asarray(h_graph, dtype=float))
        if rebuild:
            with sp.deform_topography():
                sp._write_variable(sp.topography, h_graph)
        else:
            sp._write_variable(sp.topography, h_graph)

    def _graph_from_owned(self, values_owned):
        graph = np.zeros(self.sp.npoints)
        graph[self.owned] = values_owned
        return self.sp._sync(graph)

    def unit_vectors(self):
        """Owned node directions (sphere) or None."""
        return unit_vectors(np.asarray(self.sp.coords)[self.owned]) if self.geometry == "sphere" else None

    def node_area(self):
        return np.asarray(self.sp.area)[self.owned]

    # ------------------------------------------------------------ interface

    def node_positions(self):
        sp = self.sp
        coords = np.asarray(sp.coords)[self.owned]
        h = self._h_graph()[self.owned]
        if self.geometry == "sphere":
            return unit_vectors(coords) * (self.radius + h)[:, None]
        return np.column_stack((coords[:, 0], coords[:, 1], h))

    def elevation(self):
        return self._h_graph()[self.owned].copy()

    def elevation_at(self, points, interpolator=None):
        if interpolator is None:
            interpolator = SurfaceInterpolator(self.sp, points, self.geometry, locator=self._locator)
        return interpolator.apply(self._h_graph()), interpolator

    def split_velocity(self, v):
        """(tangential velocity, uplift rate) from velocities at the owned nodes."""
        v = np.asarray(v, dtype=float)
        if self.geometry == "sphere":
            e = self.unit_vectors()
            up = np.einsum("ij,ij->i", v, e)
            return v - up[:, None] * e, up
        return v[:, :2].copy(), v[:, 2].copy()

    def departure_points(self, v_h, dt):
        """Where the material at each owned node was ``dt`` ago (semi-Lagrangian foot)."""
        coords = np.asarray(self.sp.coords)[self.owned]
        if self.geometry == "box":
            return coords[:, :2] - np.asarray(v_h)[:, :2] * dt
        e = unit_vectors(coords)
        speed = np.linalg.norm(v_h, axis=1)
        theta = speed * dt / self.radius
        direction = np.zeros_like(e)
        moving = speed > 0.0
        direction[moving] = v_h[moving] / speed[moving, None]
        return e * np.cos(theta)[:, None] - direction * np.sin(theta)[:, None]

    def midpoint_velocity(self, v_h, dt):
        """Velocity at the mid-point of each backward trajectory (second-order departure points).

        The velocity is interpolated (from the nodal values) at the point half a
        step back; on the sphere it is projected onto the tangent plane at the
        node. A uniform velocity in a box is returned unchanged.
        """
        if self.order < 2:
            return v_h
        half = self.departure_points(v_h, 0.5 * dt)
        interp = SurfaceInterpolator(self.sp, half, self.geometry, locator=self._locator)
        v_mid = np.column_stack([interp.apply(self._graph_from_owned(v_h[:, k]))
                                 for k in range(v_h.shape[1])]) if v_h.size else v_h
        if self.geometry == "sphere" and v_h.size:
            e = self.unit_vectors()
            v_mid = v_mid - np.einsum("ij,ij->i", v_mid, e)[:, None] * e
        return v_mid

    def move(self, v_h, uplift, dt, rebuild=True):
        """Semi-Lagrangian advection with ``v_h`` over ``dt``, then ``h += uplift * dt``.

        Outflow (boundary) nodes keep their elevation when ``fixed_boundary``.
        Pits are filled afterwards when ``fill_pits``.
        """
        sp = self.sp
        h_graph = self._h_graph()
        h = h_graph[self.owned].copy()
        v_h = np.asarray(v_h, dtype=float).reshape(h.size, -1) if h.size else \
            np.zeros((0, 3 if self.geometry == "sphere" else 2))
        moving = _allmax(float(np.abs(v_h).max()) if v_h.size else 0.0) > 0.0
        if moving:
            foot = self.departure_points(self.midpoint_velocity(v_h, dt), dt)
            interp = SurfaceInterpolator(sp, foot, self.geometry, locator=self._locator)
            h = interp.apply(h_graph)
        h = h + np.asarray(uplift, dtype=float).reshape(-1) * dt
        if self.fixed_boundary:
            boundary = ~self._interior[self.owned]
            h[boundary] = h_graph[self.owned][boundary]
        self._set_h_graph(self._graph_from_owned(h), rebuild=rebuild)
        if self.fill_pits == "surface":
            self.filled_after_move += self._fill_pits()

    def _fill_pits(self, passes=50):
        """Swamp-fill closed depressions; returns the volume added (summed over ranks)."""
        h_before = self._h_graph()[self.owned]
        self._fill_pits_only(passes)
        added = float(np.sum((self._h_graph()[self.owned] - h_before) * self.node_area()))
        return _allsum(added)

    def _fill_pits_only(self, passes=50):
        sp = self.sp
        ref = self.base_level if self.base_level is not None else -np.inf
        ref = ref if np.isfinite(ref) else -1.0e300
        # swamp fill only: uwsp's patch fill smooths with a k-nearest-node cloud
        # that is cut at partition seams, so its result depends on the number of ranks
        for _ in range(passes):
            if sp.identify_global_low_points(ref_height=ref) == 0:
                break
            sp.low_points_swamp_fill(ref_height=ref)

    def stable_step(self, safety=0.5):
        """Largest stable sub-step now: ``max_substep``, or ``safety`` x the erosion model's estimate."""
        if self.max_substep is not None:
            return float(self.max_substep)
        if self.erosion is not None and hasattr(self.erosion, "estimate_dt"):
            try:
                limit = safety * float(self.erosion.estimate_dt())
                if np.isfinite(limit) and limit > 0.0:
                    return limit
            except Exception:
                pass
        return np.inf

    def erode(self, dt):
        """Fluvial erosion/deposition and hillslope diffusion over ``dt``; returns Δh_SP (owned)."""
        sp = self.sp
        h0_graph = self._h_graph()
        active = self.erosion is not None or self.hillslope is not None
        eroded = deposited = filled = 0.0
        elapsed, n = 0.0, 0
        boundary = ~self._interior
        if self.hillslope is not None and getattr(self, "_h_base", None) is not None:
            sp._write_variable(self._h_base, h0_graph)
        while active and elapsed < dt * (1.0 - 1.0e-12):
            # adaptive: the stable step shrinks as the relief grows
            step = min(dt - elapsed, self.stable_step())
            if self.erosion is not None:
                routing = self.fill_pits == "routing"
                if routing:
                    # the rivers run over the filled surface ...
                    h_true = self._h_graph()
                    self._fill_pits_only()
                    h_filled = self._h_graph()
                    lake = h_filled > h_true
                self.erosion.solve(timestep=step)
                # rates of the second (mid-point) evaluation, owned nodes only
                e = sp._graph_values(self.erosion.erosion_rate)[self.owned]
                d = sp._graph_values(self.erosion.deposition_rate)[self.owned]
                a = self.node_area()
                eroded += step * float(np.sum(e * a))
                deposited += step * float(np.sum(d * a))
                if routing:
                    # ... but the topography changes only by what they erode and deposit;
                    # a lake floor rises by deposition, at most to the water level
                    h_after = self._h_graph()
                    h_new = h_true + (h_after - h_filled)
                    h_new[lake] = np.minimum(h_new[lake], h_after[lake])
                    self._set_h_graph(h_new, rebuild=True)
            if self.hillslope is not None:
                sp.diffuse(self.hillslope, step)
            if self.fixed_boundary and boundary.any():
                h = self._h_graph()
                h[boundary] = h0_graph[boundary]
                self._set_h_graph(h, rebuild=self.erosion is not None)
            if self.fill_pits == "surface":
                # explicit stream power keeps cutting a pit (the nodal slope is not zero there)
                filled += self._fill_pits()
            elapsed += step
            n += 1
            if n > 100000:
                raise RuntimeError("surface processes: more than 1e5 sub-steps in one interval")
        h1 = self._h_graph()
        dh = (h1 - h0_graph)[self.owned]
        area = self.node_area()
        self.last_budget = {
            "dt": dt,
            "substeps": n,
            "volume_change": _allsum(float(np.sum(dh * area))),
            "eroded": _allsum(eroded),
            "deposited": _allsum(deposited),
            # volume added by pit filling (not mass conserving): during the sub-steps (part of
            # volume_change = deposited - eroded + filled, plus diffusion through a fixed boundary),
            # and after the tectonic moves of the interval (before this snapshot)
            "filled": filled,
            "filled_after_move": self.filled_after_move,
        }
        self.filled_after_move = 0.0
        self.time += dt
        return dh

    def total_volume(self):
        """∫ h dA over the surface (owned nodes, summed over ranks)."""
        return _allsum(float(np.sum(self.elevation() * self.node_area())))

    def gather(self):
        """(coordinates, elevation) of all nodes on every rank, sorted by coordinates (for tests and plots)."""
        coords = np.asarray(self.sp.coords)[self.owned]
        h = self.elevation()
        if uw.mpi.size > 1:
            coords = np.vstack(uw.mpi.comm.allgather(coords))
            h = np.concatenate(uw.mpi.comm.allgather(h))
        order = np.lexsort(np.round(coords, 9).T[::-1])
        return coords[order], h[order]


# ------------------------------------------------------------ goSPL and Badlands


def _try_import(name):
    try:
        module = importlib.import_module(name)
        return module, getattr(module, "__version__", "unknown version"), None
    except Exception as exc:                           # ImportError, or a broken build
        return None, None, f"{type(exc).__name__}: {exc}"


class _ExternalSurface(SurfaceModel):
    """Common part of the adapters for external landscape codes (import checks only, for now)."""

    package = None
    name = None
    plan = ""

    @classmethod
    def available(cls):
        """(importable, version or error message)."""
        module, version, error = _try_import(cls.package)
        return (module is not None), (version if module is not None else error)

    def __init__(self, *args, **kwargs):
        module, version, error = _try_import(self.package)
        if module is None:
            raise ImportError(f"{self.name} adapter: cannot import '{self.package}' ({error}). "
                              f"Install it to use {self.name} as the surface model.")
        self.module = module
        self.version = version
        self.args, self.kwargs = args, kwargs

    def _todo(self, what):
        raise NotImplementedError(f"{self.name} adapter: {what} is not implemented yet. {self.plan}")

    def node_positions(self):
        self._todo("node_positions")

    def elevation(self):
        self._todo("elevation")

    def move(self, v_h, uplift, dt):
        self._todo("move")

    def erode(self, dt):
        self._todo("erode")

    def elevation_at(self, points, interpolator=None):
        self._todo("elevation_at")


class GoSPLSurface(_ExternalSurface):
    """goSPL (Salles et al. 2020) as the surface model — import check only.

    Planned (implementation plan, step 4): build the goSPL mesh from the SP
    nodes, pass vertical and horizontal displacement through goSPL's tectonic
    forcing (``advects = True``: goSPL advects its own topography), snapshot
    the elevation after the tectonic step and return the difference after
    goSPL's step, as DES v2.0 does through ``gospl_extensions``. Validation:
    the same Δh_SP as :class:`UwspSurface` with the same law on the same mesh.
    """

    package = "gospl"
    name = "goSPL"
    advects = True
    plan = "Planned in step 4 of the plan (see the class docstring)."


class BadlandsSurface(_ExternalSurface):
    """Badlands (Salles et al.) as the surface model — import check only.

    Planned (implementation plan, step 5): drive ``badlands.model.Model`` with
    the surface displacement through its tectonic input, on a sub-communicator,
    for box geometry only (Badlands is planar), and reproduce a
    UWGeodynamics–Badlands collision run.
    """

    package = "badlands"
    name = "Badlands"
    advects = True
    plan = "Planned in step 5 of the plan (see the class docstring)."


def available_surface_models():
    """Which surface models can be used here: {name: (available, version or reason)}."""
    out = {"uwsp": (True, "built in")}
    for cls in (GoSPLSurface, BadlandsSurface):
        out[cls.name] = cls.available()
    return out
