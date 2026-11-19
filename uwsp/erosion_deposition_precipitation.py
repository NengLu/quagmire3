r"""Precipitation-dependent stream-power erosion and deposition (goSPL; Husson et al. 2022).

The landscape model of Husson et al. (2022, *Sci. Rep.* 12, 19012, Eq. 1),
run with goSPL, is

.. math::

    \frac{\partial z}{\partial t} = U + \kappa \nabla^2 z - \epsilon\, P^d\, (PA)^m\, |\nabla z|^n ,

with :math:`U` the vertical land motion, :math:`\kappa` the soil-creep
diffusivity, :math:`\epsilon` the erodibility, :math:`P` the local mean annual
precipitation rate, :math:`PA` the water flux (the upstream integral of the
precipitation, :math:`Q = \int_{\mathrm{up}} P\, dA`), and :math:`m, n, d`
exponents. Husson et al. used :math:`\kappa = 5\times10^{-3}` m\ :sup:`2`/yr,
:math:`\epsilon = 4\times10^{-6}` m\ :sup:`-1` yr\ :sup:`-1`, :math:`m = 0.5`,
:math:`n = 1` and :math:`d = 0.42`. (Eq. 1 writes the fluvial term with a plus
sign; it is the erosion rate and lowers :math:`z`.)

goSPL (``surfproc``: ``sedfactor``, ``K``, ``d``, ``m``, ``n``, ``G``) writes
the erosion as :math:`E = (K P^d)(\bar P A)^m S^n`: the :math:`P^d` factor
(Murphy et al. 2016, :math:`d \approx 0.42`; goSPL's default :math:`d = 0`
removes it) makes wetter places more erodible for the same water flux. Its
continental deposition coefficient :math:`G` (default 0, purely
detachment-limited) gives the sedimentation-aware model of Yuan et al. (2019),

.. math::

    \frac{\partial z}{\partial t} = U - K P^d (\bar P A)^m S^n + \frac{G}{\bar P A}\, Q_s ,
    \qquad Q_s = \int_{\mathrm{up}} \left( E - D \right) dA ,

with :math:`Q_s` the sediment flux. Here :math:`Q_s` at each node includes its
own net erosion, :math:`Q_{s,i} = Q_{s,\mathrm{in},i} + (E_i - D_i) A_i` with
:math:`D_i = G Q_{s,i} / Q_i`, so

.. math::

    Q_{s,i} = \frac{Q_{s,\mathrm{in},i} + E_i A_i}{1 + G A_i / Q_i},

solved node by node down the flow network (Yuan et al.'s implicit treatment,
mass conserving: what is not deposited is passed on, and leaves at the outflow
nodes). :math:`G` is dimensionless when :math:`P` is (as in Yuan et al.);
with :math:`P` in m/yr the deposition is :math:`G Q_s / Q` per unit of
:math:`P`.

:class:`ErosionDepositionPrecipitation` computes erosion and deposition and
adds :math:`U`; the diffusion term is :class:`underworld3.systems.Diffusion`
on ``sp.topography``.

**Seasons (an addition here, not in goSPL).** The rates are not linear in
:math:`P`, so a monsoon that delivers the annual rainfall in a few wet months
erodes at a different long-term rate than the same rainfall spread over the
year. ``precipitation`` may be a list of ``(P_season, fraction_of_year)``
pairs: the rates are computed for each season with that season's precipitation
*rate* and averaged with the fractions as weights, the mean rate over a time
step of many years. The :math:`P^d` factor uses the precipitation of each
season.
"""

import numpy as np
from petsc4py import PETSc

import underworld3 as uw

from .erosion_deposition import ErosionDeposition


class ErosionDepositionPrecipitation(ErosionDeposition):
    r"""Erosion :math:`\epsilon P^d (PA)^m S^n`, deposition :math:`G Q_s / (PA)`, and uplift.

    Parameters
    ----------
    sp : uwsp.Quagmire
    precipitation : expression, MeshVariable, number, array, callable, or list of (P, fraction)
        Precipitation rate :math:`P` (e.g. m/yr). A callable ``precipitation(t)``
        returning any of these is evaluated at the model time; a list of
        ``(P_season, fraction)`` pairs (fractions summing to 1) gives seasonal
        averaging (module notes).
    m, n, d : float
        Exponents of the water flux, slope and local precipitation
        (Husson et al. 2022: 0.5, 1, 0.42; goSPL defaults 0.5, 1, 0).
    erodibility : float
        :math:`\epsilon` (goSPL ``K``; Husson et al. 2022: 4e-6).
    G : float, default 0
        Continental deposition coefficient (goSPL ``G``). 0: erosion only
        (Eq. 1 as written); > 0: Yuan et al. (2019) deposition.
    uplift : expression, MeshVariable, number or array, default 0
        Vertical land motion :math:`U` (positive up).
    slope : {"downstream", "nodal"}, default "downstream"
        The slope :math:`S`. ``"downstream"`` (default):
        ``sp.downstream_slope()``, the drop to the receivers over their
        distance (upwind, as in Braun & Willett 2013 / goSPL). ``"nodal"``:
        ``sp.slope``, the gradient magnitude of the P1 topography averaged at
        the node (the original Quagmire). With the explicit time stepping of
        :meth:`solve` the nodal slope is unstable for :math:`n \geq 1`, even
        at half of :meth:`estimate_dt` (examples/Benchmarks/B4, B5).

    Attributes
    ----------
    discharge : MeshVariable
        Year-mean water flux :math:`Q = \int_{\mathrm{up}} P\, dA` (``PA``).
    precipitation_rate : MeshVariable
        Year-mean precipitation :math:`\bar P`.
    erosion_rate, deposition_rate : MeshVariable
        Year-mean :math:`E` and :math:`D`.
    sediment_flux : MeshVariable
        Year-mean :math:`Q_s` leaving each node downhill (volume per time).
    time : float
        Model time, advanced by :meth:`solve`.

    Examples
    --------
    >>> ed = ErosionDepositionPrecipitation(sp, precipitation=P, m=0.5, n=1.0, d=0.42,
    ...                                     erodibility=4.0e-6, G=1.0, uplift=1.0e-4)
    >>> dt = ed.estimate_dt()
    >>> ed.solve(timestep=dt)
    """

    _instances = {}

    def __init__(self, sp, precipitation, m=0.5, n=1.0, d=0.42, erodibility=4.0e-6, G=0.0,
                 uplift=0.0, slope="downstream"):
        if slope not in ("nodal", "downstream"):
            raise ValueError(f"slope must be 'nodal' or 'downstream', got {slope!r}")
        self.slope = slope
        self.sp = sp
        self.precipitation = precipitation
        self.m = m
        self.n = n
        self.d = d
        self.efficiency = erodibility
        self.G = G
        self.uplift = uplift
        self.deposition_law = "yuan2019" if G > 0 else "none"
        self.time = 0.0

        # Several models may share a surface (e.g. to compare climates): number
        # their variables so that each has its own.
        mesh = sp.mesh
        count = ErosionDepositionPrecipitation._instances.get(id(mesh), 0)
        ErosionDepositionPrecipitation._instances[id(mesh)] = count + 1
        tag = "" if count == 0 else f"_{count}"

        def variable(name, symbol):
            return uw.discretisation.MeshVariable(name + tag, mesh, 1, degree=1, varsymbol=symbol + tag)

        self.discharge = variable("PA", r"PA")
        self.precipitation_rate = variable("P_mean", r"\bar P")
        self.erosion_rate = variable("E_P", r"E")
        self.deposition_rate = variable("D_P", r"D")
        self.sediment_flux = variable("Q_s", r"Q_s")

    # ------------------------------------------------------------------ inputs

    @property
    def erodibility(self):
        """:math:`\\epsilon` (stored as ``efficiency`` for the parent class)."""
        return self.efficiency

    @erodibility.setter
    def erodibility(self, value):
        self.efficiency = value

    @property
    def stream_power_fn(self):
        r""":math:`\bar P^d Q^m S^n \mathcal{M}` as a sympy expression (year-mean fields, no seasons)."""
        return (self.precipitation_rate.sym[0] ** self.d * self.discharge.sym[0] ** self.m
                * self.sp.slope.sym[0] ** self.n * self.sp.mask.sym[0])

    def seasons(self, time=None):
        """The precipitation as a list of ``(graph array, fraction_of_year)`` at ``time``."""
        precipitation = self.precipitation
        if callable(precipitation) and not isinstance(precipitation, uw.discretisation.MeshVariable):
            precipitation = precipitation(self.time if time is None else time)
        if not isinstance(precipitation, (list, tuple)):
            precipitation = [(precipitation, 1.0)]
        total = sum(float(f) for _, f in precipitation)
        if not np.isclose(total, 1.0):
            raise ValueError(f"season fractions must sum to 1, got {total}")
        return [(np.maximum(self.sp._graph_values(p), 0.0), float(f)) for p, f in precipitation]

    # ------------------------------------------------------------------ rates

    def _sediment_flux(self, erosion, water_flux, mask):
        r"""Yuan et al. (2019) sediment flux :math:`Q_s` leaving each node (graph array).

        Jacobi sweeps of :math:`Q_s = (\mathbf{D} Q_s + E A) / (1 + G A / Q)`
        down the flow network; it converges after as many sweeps as the
        longest flow path, like :meth:`Quagmire.cumulative_flow`.
        """
        sp = self.sp
        g = self.G * mask                                    # no deposition on outflow nodes
        scale = 1.0 / (1.0 + g * sp.area / np.maximum(water_flux, 1.0e-30))

        def to_global(local):
            vec = sp.gvec.duplicate()
            sp.lvec.setArray(local)
            sp.dm.localToGlobal(sp.lvec, vec, addv=PETSc.InsertMode.INSERT_VALUES)
            return vec

        source, factor = to_global(erosion * sp.area), to_global(scale)
        flux = source.copy()
        flux.pointwiseMult(flux, factor)
        incoming, change = sp.gvec.duplicate(), sp.gvec.duplicate()
        tolerance = 1.0e-10 * max(flux.max()[1], 1.0e-300)

        for _ in range(10 * sp.gvec.getSize() + 10):
            sp.downhillMat.mult(flux, incoming)
            incoming.axpy(1.0, source)
            incoming.pointwiseMult(incoming, factor)
            change.waxpy(-1.0, flux, incoming)
            flux, incoming = incoming, flux
            if change.norm(PETSc.NormType.INFINITY) <= tolerance:
                break

        sp.dm.globalToLocal(flux, sp.lvec)
        result = sp.lvec.array.copy()
        for vec in (source, factor, flux, incoming, change):
            vec.destroy()
        return result

    def update_rates(self):
        r"""Year-mean erosion and deposition rates for the current topography.

        For each season :math:`s` (precipitation rate :math:`P_s`, fraction of
        the year :math:`f_s`): :math:`Q = \int_{\mathrm{up}} P_s\, dA`,
        :math:`E_s = \epsilon P_s^d Q^m S^n \mathcal{M}`, and with :math:`G > 0`
        the sediment flux and :math:`D_s = G Q_s / Q`. Returned (and stored) are
        :math:`\sum_s f_s E_s` and :math:`\sum_s f_s D_s` (graph arrays).
        """
        sp = self.sp
        slope = self.slope_values()
        mask = sp._graph_values(sp.mask)

        mean_p, mean_q = np.zeros(sp.npoints), np.zeros(sp.npoints)
        erosion, deposition, sediment = (np.zeros(sp.npoints) for _ in range(3))

        for season, (p, fraction) in enumerate(self.seasons()):
            q = sp.cumulative_flow(p * sp.area, warm_start=f"discharge:{self._flow_key}:{season}")
            e = self.efficiency * p ** self.d * q ** self.m * slope ** self.n * mask
            if self.G > 0.0:
                qs = self._sediment_flux(e, q, mask)
                dep = self.G * mask * qs / np.maximum(q, 1.0e-30)
            else:
                qs = sp.cumulative_flow(e * sp.area, warm_start=f"sediment:{self._flow_key}:{season}")
                dep = np.zeros_like(e)
            mean_p += fraction * p
            mean_q += fraction * q
            erosion += fraction * e
            deposition += fraction * dep
            sediment += fraction * qs

        sp._write_variable(self.precipitation_rate, mean_p)
        sp._write_variable(self.discharge, mean_q)
        sp._write_variable(self.erosion_rate, erosion)
        sp._write_variable(self.deposition_rate, deposition)
        sp._write_variable(self.sediment_flux, sediment)
        return erosion, deposition

    def uplift_rate(self):
        """:math:`U` at the graph nodes."""
        return self.sp._graph_values(self.uplift)

    def dz_dt(self):
        r""":math:`U - E + D` (graph array; the diffusion term is not included)."""
        erosion, deposition = self.update_rates()
        return self.uplift_rate() + deposition - erosion

    def sediment_to_outflow(self):
        """Year-mean sediment flux leaving the surface through the outflow nodes (summed over ranks)."""
        sp = self.sp
        outflow = sp.identify_outflow_points()
        local = float(np.sum(self.sediment_flux.array[outflow, 0, 0]))
        return uw.mpi.comm.allreduce(local) if uw.mpi.size > 1 else local

    def solve(self, timestep, steps=1):
        r"""Advance ``sp.topography`` by ``steps`` mid-point (RK2) steps of :math:`U - E + D`."""
        sp = self.sp
        for _ in range(int(steps)):
            h0 = sp._graph_values(sp.topography)
            sp._set_height(h0 + 0.5 * timestep * self.dz_dt())
            self.time += 0.5 * timestep
            sp._set_height(h0 + timestep * self.dz_dt())
            self.time += 0.5 * timestep
        return
