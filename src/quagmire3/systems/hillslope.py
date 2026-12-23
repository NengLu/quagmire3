r"""Hillslope processes on a :class:`quagmire3.Quagmire` surface (``quagmire3.systems.hillslope``).

Hillslope creep moves soil down the gradient of the surface,

.. math::

    \frac{\partial h}{\partial t} = \nabla \cdot \big(\kappa(S)\, \nabla h\big),
    \qquad S = |\nabla h| ,

solved by :class:`underworld3.systems.Diffusion` with ``sp.topography`` as its
unknown. :class:`HillslopeDiffusion` sets up that solver with one of these laws
for the diffusivity :math:`\kappa`:

==============  ==============================================================================
``"linear"``    :math:`\kappa = \kappa_0` (Culling 1960)
``"nonlinear"`` :math:`\kappa = \kappa_0 / \big(1 - (S/S_c)^2\big)`, with
                :math:`(S/S_c)^2` capped at ``max_ratio`` (Roering et al. 1999)
``"threshold"`` :math:`\kappa = \kappa_0 + \tfrac12 \kappa_1 \big[1 + \tanh\big((S - S_c)/w\big)\big]`,
                a smooth switch to fast transport above the critical slope
                (examples/1_Tutorials/T3_SurfaceProcesses/T3.2)
==============  ==============================================================================

or any sympy expression passed as ``diffusivity`` (it may use :attr:`HillslopeDiffusion.S`).
The parameters are ``uw.expression`` objects, so they can be changed between steps
(``hill.kappa_0.sym = 2.0``).

Each :meth:`HillslopeDiffusion.solve` goes through :meth:`quagmire3.Quagmire.diffuse`,
which first brings the solver's history up to date with any change made to the
topography since its last solve (erosion, uplift, pit filling), then rebuilds the
flow network.
"""

import numpy as np
import sympy
import underworld3 as uw

from ..units import to_model, to_physical
from .._view import Viewable, form, term

__all__ = ["HillslopeDiffusion"]


class HillslopeDiffusion(Viewable):
    r"""Hillslope creep :math:`\partial_t h = \nabla\cdot(\kappa\nabla h)` of ``sp.topography``.

    Parameters
    ----------
    sp : quagmire3.Quagmire
    diffusivity : float, quantity or sympy expression
        :math:`\kappa_0` for the ``"linear"``, ``"nonlinear"`` and ``"threshold"``
        laws (e.g. ``uw.quantity(0.01, "m**2/yr")``); or, with ``law=None``, the whole
        diffusivity as an expression (in model units).
    law : {"linear", "nonlinear", "threshold", None}
    critical_slope : float
        :math:`S_c` (``"nonlinear"`` and ``"threshold"``).
    kappa_1, width : float
        Extra diffusivity above :math:`S_c` and the width of the switch (``"threshold"``).
    max_ratio : float
        Cap on :math:`(S/S_c)^2` in the ``"nonlinear"`` law (keeps :math:`\kappa` finite).
    theta : float
        Passed to ``uw.systems.Diffusion``. Its current result does not depend on ``theta``:
        ``order=1`` is backward Euler whatever ``theta`` is
        (``examples/3_Benchmarks_Numerical/N2``).
    order : int
        Order of the solver's time derivative: 1 (backward Euler, first order in time) or
        2 (BDF2, second order).
    tolerance : float, default 1e-8
        Relative tolerance of the solver (``solver.tolerance``). With closed boundaries creep
        conserves volume only as far as the solve converges: underworld3's default (1e-4)
        lets the volume drift by about 5e-6 of itself in the first step, by an amount that
        depends on the partition, and the flow network amplifies that partition dependence
        into different landscapes on different numbers of ranks. 1e-8 brings the drift to
        about 1e-11 (``examples/3_Benchmarks_Numerical/N3``, ``N4``); the solve is a few Krylov
        iterations, so the cost is small. Use 1e-10 for runs that must agree to round-off
        across rank counts.

    Attributes
    ----------
    solver : underworld3.systems.Diffusion
    S : sympy
        :math:`|\nabla h|` (regularised).
    diffusivity_fn : sympy
        The diffusivity :math:`\kappa(S)` given to the solver.
    kappa_0, kappa_1, critical_slope, width : underworld3 expressions

    Examples
    --------
    >>> hill = HillslopeDiffusion(sp, diffusivity=1.0e-2)
    >>> hill.view()                             # its equation and inputs
    >>> dt = min(transport.estimate_dt(), hill.estimate_dt())
    >>> transport.solve(timestep=dt)
    >>> hill.solve(timestep=dt)
    """

    _instances = {}

    def __init__(self, sp, diffusivity=1.0, law="linear", critical_slope=1.0, kappa_1=1.0, width=0.05,
                 max_ratio=0.99, theta=0.5, order=1, tolerance=1.0e-8):
        if law not in ("linear", "nonlinear", "threshold", None):
            raise ValueError(f"law must be 'linear', 'nonlinear', 'threshold' or None, got {law!r}")
        self.sp = sp
        self.law = law
        self.theta, self.order = theta, order
        diffusivity = to_model(diffusivity, "m**2/yr")
        kappa_1 = to_model(kappa_1, "m**2/yr")
        mesh = sp.mesh
        count = HillslopeDiffusion._instances.get(id(mesh), 0)
        HillslopeDiffusion._instances[id(mesh)] = count + 1
        tag = "" if count == 0 else f"_{count}"

        grad_h = sp.topography.gradient()
        self.S = sympy.sqrt(sum(g ** 2 for g in grad_h) + 1.0e-24)

        self.kappa_0 = uw.expression(r"\kappa_0" + tag, diffusivity if law is not None else 0.0,
                                     "hillslope diffusivity")
        self.kappa_1 = uw.expression(r"\kappa_1" + tag, kappa_1, "extra diffusivity above the critical slope")
        self.critical_slope = uw.expression(r"S_c" + tag, critical_slope, "critical hillslope gradient")
        self.width = uw.expression(r"w_S" + tag, width, "width of the threshold switch")

        # the law as a function of a plain slope symbol s, then with s = |grad h|
        s = sympy.Symbol("s", nonnegative=True)
        if law == "linear":
            self._law = self.kappa_0 + 0 * s
        elif law == "nonlinear":
            self._law = self.kappa_0 / (1 - sympy.Min((s / self.critical_slope) ** 2, max_ratio))
        elif law == "threshold":
            self._law = self.kappa_0 + 0.5 * self.kappa_1 * (1 + sympy.tanh((s - self.critical_slope) / self.width))
        else:
            self._law = None
        self._s = s
        self.diffusivity_fn = diffusivity if law is None else self._law.subs(s, self.S)

        self.solver = uw.systems.Diffusion(mesh, sp.topography, theta=theta, order=order)
        self.solver.constitutive_model = uw.constitutive_models.DiffusionModel
        self.solver.constitutive_model.Parameters.diffusivity = self.diffusivity_fn
        self.solver.tolerance = float(tolerance)

    _LAWS = {"linear": "linear (Culling 1960)", "nonlinear": "nonlinear (Roering et al. 1999)",
             "threshold": "threshold: a smooth switch above the critical slope", None: "given as an expression"}

    def describe(self):
        """The equation this process solves and its inputs, as a record in underworld3's form."""
        # shown without the instance tag of a second model on the mesh (\kappa_0_1 is not LaTeX)
        shown = {self.kappa_0: r"\kappa_0", self.kappa_1: r"\kappa_1", self.critical_slope: "S_c",
                 self.width: "w_S"}
        kappa = self.diffusivity_fn if self._law is None else self._law.xreplace(
            {self._s: sympy.Symbol("S"), **{e: sympy.Symbol(name) for e, name in shown.items()}})
        terms = [] if self.law is None else [
            term("kappa_0", self.kappa_0, "hillslope diffusivity", shown[self.kappa_0])]
        if self.law in ("nonlinear", "threshold"):
            terms.append(term("critical_slope", self.critical_slope, "critical hillslope gradient", "S_c"))
        if self.law == "threshold":
            terms += [term("kappa_1", self.kappa_1, "extra diffusivity above the critical slope", r"\kappa_1"),
                      term("width", self.width, "width of the switch", "w_S")]
        return {"kind": "surface process", "name": type(self).__name__,
                "summary": "Hillslope creep of the topography.",
                "facts": {"law": self._LAWS[self.law],
                          "solver": f"underworld3.systems.Diffusion (order = {self.order}, tolerance = {self.solver.tolerance:g})",
                          "values": "model units"},
                "forms": {"topography": form(r"\frac{\partial h}{\partial t}", r"\nabla \cdot (\kappa \nabla h)",
                                             "dh/dt = div(kappa grad h)"),
                          "diffusivity": form(r"\kappa", sympy.latex(kappa), f"kappa = {kappa}",
                                              "with S = |grad h|")},
                "terms": terms}

    def add_dirichlet_bc(self, value, boundary):
        """Hold the height at ``value`` on ``boundary``; other boundaries are closed (no flux)."""
        self.solver.add_dirichlet_bc(value, boundary)

    def estimate_dt(self, units=None):
        """The solver's stable timestep estimate: model time, or a quantity in ``units``."""
        dt = to_model(self.solver.estimate_dt(), "yr")
        dt = float(np.squeeze(dt))
        return dt if units is None else to_physical(dt, units)

    def diffusivity(self):
        """:math:`\\kappa` at the nodes (numpy, in the row order of ``sp.topography``).

        The law is evaluated with the nodal slope ``sp.slope`` (the solver itself evaluates
        it at its quadrature points). A custom ``diffusivity`` (``law=None``) goes through
        ``uw.function.evaluate``, which for a nonlinear function of :math:`\\nabla h` is
        only approximate at the nodes.
        """
        if self._law is None:
            return np.asarray(uw.function.evaluate(self.diffusivity_fn,
                                                   self.sp.topography.coords)).reshape(-1)
        params = {p: float(sympy.sympify(p.sym)) for p in
                  (self.kappa_0, self.kappa_1, self.critical_slope, self.width)}
        law = sympy.lambdify(self._s, self._law.subs(params), "numpy")
        slope = np.asarray(self.sp.slope.array[:, 0, 0])
        return np.broadcast_to(np.asarray(law(slope), dtype=float), slope.shape).copy()

    def solve(self, timestep):
        """One step of creep of ``sp.topography``, then a rebuild of the flow network.

        ``timestep`` is model time or a quantity (``uw.quantity(10, "kyr")``)."""
        self.sp.diffuse(self.solver, to_model(timestep, "yr"))
