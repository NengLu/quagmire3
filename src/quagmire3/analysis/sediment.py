r"""Sediment budgets of a quagmire3 model run: erosion, deposition and export through time.

Two independent records are kept for every step added with :meth:`SedimentBudget.add`.

**From the topography.** The tectonics-corrected surface change since the
first step,

.. math::

    \Delta z_i(t) = z_i(t) - z_i(t_0) - U_i\,(t - t_0),

is deposition where positive and erosion where negative. With nodal areas
:math:`a_i`, the eroded and deposited volumes are
:math:`V_e = \sum_i a_i \max(-\Delta z_i, 0)` and
:math:`V_d = \sum_i a_i \max(\Delta z_i, 0)`, and :math:`V_e - V_d` has left
the surface (through the outflow boundary or into pits).

**From the rates** (if the erosion rate :math:`E` and deposition rate :math:`D`
were saved, e.g. ``E_P`` and ``D_P`` of
:class:`quagmire3.ErosionDepositionPrecipitation`). The sediment flux leaving each
node is the upstream integral

.. math::

    Q_s = \int_{\mathrm{up}} (E - D)\, dA ,

a sympy expression of the two MeshVariables handed to
:meth:`quagmire3.Quagmire.upstream_integral`. The flux the interior nodes hand to the
outflow nodes (the river mouths) is the export rate, which equals :math:`\sum_i a_i (E_i - D_i)` (mass balance).
Integrated in time it should match :math:`V_e - V_d` of the topography, up to the
time sampling of the saved steps.
"""

import numpy as np
import underworld3 as uw

from .._view import Viewable, form, record, term
from .network import _Gather

__all__ = ["SedimentBudget"]


def _trapz(y, x):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x))) if len(x) > 1 else 0.0


class SedimentBudget(Viewable):
    """Erosion, deposition and sediment export of a sequence of model steps.

    Parameters
    ----------
    sp : quagmire3.Quagmire
        The surface the steps are loaded onto (e.g. ``ModelOutput.sp``).
    uplift : expression, MeshVariable, number or array
        Rock uplift rate :math:`U`, removed from the surface change (constant in time).

    Examples
    --------
    >>> budget = SedimentBudget(out.sp, uplift=U_fn)
    >>> for i in out.steps:
    ...     out.load(i)
    ...     budget.add(out.time(i), erosion_rate=out.read("E_P", i), deposition_rate=out.read("D_P", i))
    >>> budget.volumes()["exported"]
    """

    def __init__(self, sp, uplift=0.0):
        self.sp = sp
        self._gather = _Gather(sp)
        self.uplift = uplift
        self.uplift_values = self._gather.to_global(sp._graph_values(uplift))
        self.nodal_area = self._gather.to_global(sp.area)
        self.outflow = self._gather.to_global(~np.asarray(sp.bmask)).astype(bool)
        self.sediment_flux = uw.discretisation.MeshVariable("Qs_budget", sp.mesh, 1, degree=1,
                                                             varsymbol=r"Q_s")
        self.records = []

    def __len__(self):
        return len(self.records)

    @property
    def times(self):
        return np.array([r["time"] for r in self.records])

    def describe(self):
        """The steps recorded and the volumes they give, as a record in underworld3's form."""
        t = self.times
        return record(
            "sediment budget", None,
            "Erosion, deposition and export of a model run, from the topography and the rates.",
            facts={"steps": len(self), "time": f"{t.min():.6g} to {t.max():.6g}" if t.size else "no step yet"},
            forms={"change": form(r"\Delta z_i(t)", r"z_i(t) - z_i(t_0) - U_i \, (t - t_0)",
                                  "dz_i(t) = z_i(t) - z_i(t_0) - U_i (t - t_0)",
                                  "deposition where positive, erosion where negative"),
                   "eroded": form("V_e", r"\sum_i a_i \max(-\Delta z_i, 0)", "V_e = sum_i a_i max(-dz_i, 0)"),
                   "deposited": form("V_d", r"\sum_i a_i \max(\Delta z_i, 0)", "V_d = sum_i a_i max(dz_i, 0)"),
                   "sediment flux": form("Q_s", r"\int_{\mathrm{up}} (E - D) \, dA",
                                         "Q_s = integral upstream of (E - D) dA",
                                         "from the rates, if saved; what reaches the outflow nodes is the export")},
            terms=[term("uplift", self.uplift, "vertical land motion", "U")])

    def add(self, time, topography=None, erosion_rate=None, deposition_rate=None):
        """Record a step: the current (or given) topography, and the rates if given. Collective.

        The flow network of ``sp`` must be that of this step (load it first)
        for the sediment flux to be routed correctly.
        """
        sp, g = self.sp, self._gather
        z = g.to_global(sp._graph_values(sp.topography if topography is None else topography))
        record = {"time": float(time), "z": z}
        if erosion_rate is not None:
            def as_fn(f):
                return f.sym[0] if isinstance(f, uw.discretisation.MeshVariable) else f

            E_fn = as_fn(erosion_rate)
            D_fn = 0 if deposition_rate is None else as_fn(deposition_rate)
            record["E"] = g.to_global(sp._graph_values(E_fn))
            record["D"] = g.to_global(sp._graph_values(D_fn))
            if isinstance(E_fn, np.ndarray) or isinstance(D_fn, np.ndarray):
                # nodal arrays: integrate their difference as an array
                net = np.asarray(sp._graph_values(E_fn) - sp._graph_values(D_fn))
                sp._write_variable(self.sediment_flux, sp.cumulative_flow(net * sp.area))
            else:
                # fields or expressions: Q_s = int_up (E - D) dA, a sympy expression
                sp.upstream_integral(E_fn - D_fn, output=self.sediment_flux)
            qs = sp._graph_values(self.sediment_flux)
            record["Qs"] = g.to_global(qs)
            record["mouth"] = g.to_global(self._mouth_flux(qs))
        self.records.append(record)
        return record

    def _mouth_flux(self, qs):
        """Sediment flux arriving at each outflow node from the interior (graph array).

        The flux handed over by the interior nodes, :math:`\\mathbf D (Q_s \\mathcal M)`: on a flat
        outflow edge the flow network also passes water from one boundary node to the next,
        so :math:`Q_s` summed over the boundary would count the same sediment several times.
        """
        from petsc4py import PETSc
        sp = self.sp
        interior = np.where(np.asarray(sp.bmask), qs, 0.0)
        vec, out = sp.gvec.duplicate(), sp.gvec.duplicate()
        sp.lvec.setArray(interior)
        sp.dm.localToGlobal(sp.lvec, vec, addv=PETSc.InsertMode.INSERT_VALUES)
        sp.downhillMat.mult(vec, out)
        sp.dm.globalToLocal(out, sp.lvec)
        mouth = np.where(np.asarray(sp.bmask), 0.0, sp.lvec.array)
        vec.destroy()
        out.destroy()
        return mouth

    # ------------------------------------------------------------ topography

    def change(self, step=-1, reference=0):
        r"""Tectonics-corrected surface change :math:`\Delta z` of a record (> 0: deposition)."""
        r1, r0 = self.records[step], self.records[reference]
        return r1["z"] - r0["z"] - self.uplift_values * (r1["time"] - r0["time"])

    def deposit_thickness(self, step=-1, reference=0):
        return np.maximum(self.change(step, reference), 0.0)

    def erosion_depth(self, step=-1, reference=0):
        return np.maximum(-self.change(step, reference), 0.0)

    def volumes(self, reference=0, mask=None):
        """Eroded, deposited and exported volumes since ``reference``, for every record.

        ``mask``: restrict to some nodes (e.g. ``network.basin_values == 0``).
        """
        a = self.nodal_area if mask is None else np.where(mask, self.nodal_area, 0.0)
        eroded = np.array([np.sum(a * self.erosion_depth(k, reference)) for k in range(len(self))])
        deposited = np.array([np.sum(a * self.deposit_thickness(k, reference)) for k in range(len(self))])
        return {"time": self.times, "eroded": eroded, "deposited": deposited, "exported": eroded - deposited}

    # ------------------------------------------------------------ rates

    def rates(self):
        """Sediment production, deposition and export rates of the records that have rates.

        ``export`` is the flux handed to the outflow nodes (:meth:`outlet_fluxes`);
        ``production - deposition`` is the same number by mass balance.
        """
        keep = [k for k, r in enumerate(self.records) if "E" in r]
        a = self.nodal_area
        prod = np.array([np.sum(a * self.records[k]["E"]) for k in keep])
        dep = np.array([np.sum(a * self.records[k]["D"]) for k in keep])
        export = np.array([np.sum(self.records[k]["mouth"]) for k in keep])
        return {"time": self.times[keep], "production": prod, "deposition": dep, "export": export}

    def integrated_rates(self):
        """Time integrals (trapezoid over the records) of :meth:`rates`, from the first record."""
        r = self.rates()
        t = r["time"]
        out = {"time": t}
        for name in ("production", "deposition", "export"):
            out[name] = np.array([_trapz(r[name][:k + 1], t[:k + 1]) for k in range(t.size)])
        return out

    def outlet_fluxes(self, step=-1, top=10):
        """The largest sediment fluxes reaching the outflow boundary (river mouths): ``(nodes, fluxes)``.

        Needs the rates. The fluxes are those arriving at each outflow node
        from the interior.
        """
        mouth = self.records[step]["mouth"]
        nodes = np.flatnonzero(self.outflow)
        order = np.argsort(-mouth[nodes])[:top]
        return nodes[order], mouth[nodes[order]]

    # ------------------------------------------------------------ deposits

    def by_basin(self, labels, step=-1, reference=0):
        """Eroded and deposited volume of each label (e.g. ``network.basin_values``).

        Returns ``(ids, eroded, deposited)``.
        """
        labels = np.asarray(labels)
        ids = np.unique(labels[labels >= 0])
        change = self.change(step, reference)
        a = self.nodal_area
        eroded = np.array([np.sum((a * np.maximum(-change, 0))[labels == i]) for i in ids])
        deposited = np.array([np.sum((a * np.maximum(change, 0))[labels == i]) for i in ids])
        return ids, eroded, deposited

    def depocentre(self, step=-1, reference=0, threshold=0.0, xy=None):
        """Area, volume, maximum thickness and centroid of the deposits thicker than ``threshold``."""
        h = self.deposit_thickness(step, reference)
        keep = h > threshold
        a = self.nodal_area
        volume = float(np.sum(a[keep] * h[keep]))
        result = {"area": float(a[keep].sum()), "volume": volume,
                  "max_thickness": float(h.max()) if h.size else 0.0}
        if xy is not None and volume > 0:
            w = a[keep] * h[keep]
            result["centroid"] = (np.asarray(xy)[keep] * w[:, None]).sum(axis=0) / w.sum()
        return result

    def nodal(self, global_values):
        """An array of this budget in the row order of the P1 MeshVariables (for plotting)."""
        return self._gather.var_order(global_values)
