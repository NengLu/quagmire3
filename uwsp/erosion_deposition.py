r"""Stream-power erosion and deposition on a :class:`uwsp.Quagmire` surface.

UW3 port of ``quagmire.equation_systems.ErosionDepositionEquation``.

The erosion rate is the stream power

.. math::

    \dot\varepsilon = K \, Q^m \, |\nabla h|^n \, \mathcal{M},
    \qquad Q = \int_{\mathrm{up}} P \, dA,

with :math:`P` the rainfall, :math:`K` the erosion efficiency and
:math:`\mathcal{M}` the interior mask (no erosion on outflow nodes). Eroded
material is carried downhill and redeposited, and the topography evolves as

.. math::

    \frac{\partial h}{\partial t} = \dot\delta - \dot\varepsilon .

Two deposition laws from Quagmire are available:

* ``"local_equilibrium"``: :math:`\dot\delta = \int_{\mathrm{up}} \dot\varepsilon \, dA`;
* ``"transport_limited"``:
  :math:`\dot\delta = \dfrac{Q / A}{\alpha \, \int_{\mathrm{up}} \dot\varepsilon \, dA \,/\, A}`.
"""

import itertools

import numpy as np
import sympy

import underworld3 as uw


class ErosionDeposition:
    r"""Stream-power erosion / deposition acting on ``sp.topography``.

    Parameters
    ----------
    sp : uwsp.Quagmire
        The surface whose topography evolves.
    rainfall : sympy expression, MeshVariable or number
        Rainfall rate :math:`P`.
    m, n : float
        Stream-power exponents on discharge and slope.
    efficiency : float
        Erosion efficiency :math:`K`.
    deposition_law : {"local_equilibrium", "transport_limited"}
    alpha : float
        Transport-limited deposition parameter :math:`\alpha`.
    slope : {"downstream", "nodal"}, default "downstream"
        The slope :math:`S` in the stream power. ``"downstream"`` (default):
        ``sp.downstream_slope()``, the drop to the receivers over their
        distance (upwind along the flow network, as in Braun & Willett 2013 /
        goSPL); stable with the explicit steps of :meth:`solve`.
        ``"nodal"``: ``sp.slope``, the gradient of the P1 topography averaged
        at the node (the original Quagmire); a centred slope that makes
        explicit stream-power erosion unstable (examples/Benchmarks/B4, B5).

    Attributes
    ----------
    discharge : MeshVariable
        :math:`Q`, the upstream integral of rainfall.
    erosion_rate, deposition_rate : MeshVariable
        :math:`\dot\varepsilon` and :math:`\dot\delta` from the last
        :meth:`update_rates`.

    Examples
    --------
    >>> ed = ErosionDeposition(sp, rainfall=1.0, m=1, n=1, efficiency=1.0e-3)
    >>> dt = ed.estimate_dt()
    >>> ed.solve(timestep=dt)
    """

    deposition_laws = ("local_equilibrium", "transport_limited")
    _flow_counter = itertools.count()

    @property
    def _flow_key(self):
        """A key for the KSP warm starts of this model, the same on every rank (not ``id``)."""
        if "_flow_key_value" not in self.__dict__:
            self._flow_key_value = next(ErosionDeposition._flow_counter)
        return self._flow_key_value

    def __init__(self, sp, rainfall, m=1.0, n=1.0, efficiency=1.0,
                 deposition_law="local_equilibrium", alpha=1.0, slope="downstream"):
        if slope not in ("nodal", "downstream"):
            raise ValueError(f"slope must be 'nodal' or 'downstream', got {slope!r}")
        self.slope = slope
        if deposition_law not in self.deposition_laws:
            raise ValueError(f"deposition_law must be one of {self.deposition_laws}")

        self.sp = sp
        self.rainfall = rainfall
        self.m = m
        self.n = n
        self.efficiency = efficiency
        self.deposition_law = deposition_law
        self.alpha = alpha

        mesh = sp.mesh
        self.discharge = uw.discretisation.MeshVariable("Q", mesh, 1, degree=1, varsymbol=r"Q")
        self.erosion_rate = uw.discretisation.MeshVariable(
            "erosion_rate", mesh, 1, degree=1, varsymbol=r"\dot\varepsilon")
        self.deposition_rate = uw.discretisation.MeshVariable(
            "deposition_rate", mesh, 1, degree=1, varsymbol=r"\dot\delta")

    def slope_values(self):
        """The slope used by the stream power (graph array): downstream or nodal, see ``slope``."""
        sp = self.sp
        return sp.downstream_slope() if self.slope == "downstream" else sp._graph_values(sp.slope)

    @property
    def stream_power_fn(self):
        r""":math:`Q^m |\nabla h|^n \mathcal{M}` as a sympy expression of the mesh variables.

        Uses the nodal slope ``sp.slope`` (a symbolic field); :meth:`update_rates`
        uses :meth:`slope_values`, which follows the ``slope`` option.
        """
        return (self.discharge.sym[0] ** self.m
                * self.sp.slope.sym[0] ** self.n
                * self.sp.mask.sym[0])

    def update_rates(self):
        """Recompute discharge, erosion and deposition rates for the current topography."""
        sp = self.sp
        sp.upstream_integral(self.rainfall, output=self.discharge)

        erosion = (self.efficiency * sp._graph_values(self.discharge) ** self.m
                   * self.slope_values() ** self.n * sp._graph_values(sp.mask))
        sp._write_variable(self.erosion_rate, erosion)

        eroded_upstream = sp.cumulative_flow(erosion * sp.area, warm_start=f"eroded:{self._flow_key}")
        if self.deposition_law == "local_equilibrium":
            deposition = eroded_upstream
        else:
            # TODO(DESIGN): ported as written in Quagmire's
            # erosion_deposition_transport_limited_flow, which has no test or
            # example; check the law (and its units) before relying on it.
            discharge = sp._graph_values(self.discharge)
            deposition = (discharge / sp.area) / (self.alpha * eroded_upstream / sp.area)
        sp._write_variable(self.deposition_rate, deposition)
        return erosion, deposition

    def estimate_dt(self, min_slope=1.0e-3, min_rate=1.0e-6):
        r"""Largest stable step: the time to change :math:`h` by one slope-length.

        .. math::

            \Delta t = \min_i \frac{(S_i + S_{\min}) \sqrt{A_i}}{\max(\dot\varepsilon_i, \dot\delta_i) + r_{\min}}
        """
        sp = self.sp
        erosion, deposition = self.update_rates()
        slope = self.slope_values()
        rate = np.maximum(erosion, deposition)
        dt_local = (slope + min_slope) * np.sqrt(sp.area) / (rate + min_rate)

        sp.lvec.setArray(dt_local)
        sp.dm.localToGlobal(sp.lvec, sp.gvec)
        return sp.gvec.min()[1]

    def solve(self, timestep, steps=1):
        r"""Advance the topography by ``steps`` midpoint (RK2) steps of size ``timestep``."""
        sp = self.sp
        for _ in range(int(steps)):
            h0 = sp._graph_values(sp.topography)

            erosion, deposition = self.update_rates()
            sp._set_height(h0 + 0.5 * timestep * (deposition - erosion))

            erosion, deposition = self.update_rates()
            sp._set_height(h0 + timestep * (deposition - erosion))
        return
