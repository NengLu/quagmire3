r"""Drainage basins of a :class:`~quagmire3.analysis.RiverNetwork`: shape, relief and hypsometry.

A basin is the set of nodes that drain to one sink of the steepest-descent
tree; basins are numbered 0, 1, ... by decreasing area (``network.basin``).

Metrics (per basin)
-------------------

==========================  ==============================================================
``area``                    :math:`\sum_i a_i` over the basin nodes (nodal areas :math:`a_i`)
``relief``                  :math:`z_{\max} - z_{\mathrm{outlet}}`
``mean_elevation``          area-weighted mean :math:`\bar z`
``hypsometric_integral``    :math:`HI = (\bar z - z_{\min}) / (z_{\max} - z_{\min})`
``mean_slope``              area-weighted mean :math:`|\nabla h|` (``sp.slope``)
``mean_ksn``                mean regression :math:`k_{sn}` of the channel nodes
``trunk_length``            :math:`L_{\max}`, the longest flow distance to the outlet
``channel_length``          :math:`\sum d_{i,r(i)}` over the channel nodes
``drainage_density``        channel length / area
``elongation_ratio``        :math:`R_e = 2\sqrt{\mathrm{area}/\pi} / L_{\max}` (Schumm 1956)
``max_order``               highest Strahler order
==========================  ==============================================================

The hypsometric curve (Strahler 1952) gives the fraction of the basin area
above each relative height :math:`(z - z_{\min})/(z_{\max} - z_{\min})`;
its integral is :math:`HI`. Its skewness and kurtosis follow Harlin (1978) as in
landspy's ``HCurve``.
"""

import numpy as np

from .._view import Viewable, form, record

__all__ = ["Basins", "hypsometric_curve"]


def hypsometric_curve(z, weights=None, bins=50):
    r"""Relative area :math:`a/A` above relative height :math:`h/H` (Strahler 1952).

    Returns ``(relative_area, relative_height, HI)``; ``relative_area`` runs
    from 1 at the lowest height to 0 at the highest.
    """
    z = np.asarray(z, dtype=float)
    w = np.ones_like(z) if weights is None else np.asarray(weights, dtype=float)
    zmin, zmax = z.min(), z.max()
    height = np.linspace(0.0, 1.0, bins + 1)
    if zmax <= zmin:
        return np.ones_like(height), height, np.nan
    rel = (z - zmin) / (zmax - zmin)
    order = np.argsort(rel)
    ws = w[order] / w.sum()
    above = np.cumsum(ws[::-1])[::-1] - 0.5 * ws               # area above each node (half its own)
    area = np.interp(height, rel[order], above)
    area[0], area[-1] = 1.0, 0.0                                # all of the basin is above its lowest point
    hi = float(np.sum(w * rel) / w.sum())
    return area, height, hi


class Basins(Viewable):
    """Basin metrics of a river network.

    Parameters
    ----------
    network : quagmire3.analysis.RiverNetwork
    min_area : float
        Basins smaller than this are left out (default: those with no channel).
    largest : int, optional
        Keep only this many of the largest basins.

    Attributes
    ----------
    ids : ndarray
        The basin labels kept (as in ``network.basin``).
    table : dict of ndarrays
        One entry per metric (module docstring), aligned with ``ids``.
    """

    def __init__(self, network, min_area=None, largest=None):
        self.network = net = network
        labels = np.arange(net.basin_sinks.size)
        has_channel = np.zeros(labels.size, dtype=bool)
        has_channel[np.unique(net.basin_values[net.is_channel & (net.basin_values >= 0)])] = True
        keep = has_channel if min_area is None else net.basin_areas >= min_area
        ids = labels[keep]
        if largest is not None:
            ids = ids[:int(largest)]
        self.ids = ids
        self._slope = net._gather.to_global(net.sp._graph_values(net.sp.slope))
        self.table = self._metrics()

    def __len__(self):
        return self.ids.size

    def describe(self):
        """The basins kept and their metrics, as a record in underworld3's form."""
        area = self.table["area"]
        return record("basins", None, "Basin metrics of a river network (module documentation for each).",
                      facts={"basins": len(self),
                             "area": (f"{area.sum():.6g} in all, {area.max():.6g} the largest"
                                      if len(self) else "none"),
                             "metrics": ", ".join(self.table)},
                      forms={"HI": form("HI", r"\frac{\bar z - z_{\min}}{z_{\max} - z_{\min}}",
                                        "HI = (mean z - z_min) / (z_max - z_min)",
                                        "hypsometric integral (Strahler 1952)"),
                             "Re": form("R_e", r"\frac{2 \sqrt{\mathrm{area} / \pi}}{L_{\max}}",
                                        "Re = 2 sqrt(area / pi) / L_max", "elongation ratio (Schumm 1956)")})

    def nodes(self, basin):
        return np.flatnonzero(self.network.basin_values == basin)

    def outlet(self, basin):
        """Node and coordinates of the outlet of a basin."""
        node = int(self.network.basin_sinks[basin])
        return node, self.network.xy[node]

    def _metrics(self):
        net = self.network
        names = ("area", "relief", "mean_elevation", "hypsometric_integral", "hypsometric_skewness",
                 "hypsometric_kurtosis", "mean_slope", "mean_ksn", "trunk_length", "channel_length",
                 "drainage_density", "elongation_ratio", "max_order", "outlet_x", "outlet_y")
        table = {name: np.full(self.ids.size, np.nan) for name in names}
        for k, b in enumerate(self.ids):
            nodes = self.nodes(b)
            a, z = net.nodal_area[nodes], net.z[nodes]
            sink = net.basin_sinks[b]
            channel = nodes[net.is_channel[nodes]]
            area = a.sum()
            table["area"][k] = area
            table["relief"][k] = z.max() - net.z[sink]
            table["mean_elevation"][k] = np.sum(a * z) / area
            curve, height, hi = hypsometric_curve(z, a)
            table["hypsometric_integral"][k] = hi
            skew, kurt = self._density_moments(curve, height)
            table["hypsometric_skewness"][k] = skew
            table["hypsometric_kurtosis"][k] = kurt
            table["mean_slope"][k] = np.sum(a * self._slope[nodes]) / area
            if channel.size:
                ksn = net.ksn_values[channel]
                table["mean_ksn"][k] = np.nanmean(ksn) if np.isfinite(ksn).any() else np.nan
                table["channel_length"][k] = net.d[channel].sum()
                table["max_order"][k] = net.order[channel].max()
            length = net.L[nodes].max()
            table["trunk_length"][k] = length
            table["drainage_density"][k] = table["channel_length"][k] / area
            table["elongation_ratio"][k] = 2.0 * np.sqrt(area / np.pi) / length if length > 0 else np.nan
            table["outlet_x"][k], table["outlet_y"][k] = net.xy[sink][:2]
        return table

    @staticmethod
    def _density_moments(curve, height):
        """Skewness and kurtosis of the hypsometric density function (Harlin 1978)."""
        density = -np.gradient(curve, height)          # d(a/A)/d(h/H) >= 0
        total = np.trapezoid(density, height)
        if total <= 0:
            return np.nan, np.nan
        density = density / total
        mean = np.trapezoid(height * density, height)
        var = np.trapezoid((height - mean) ** 2 * density, height)
        if var <= 0:
            return np.nan, np.nan
        skew = np.trapezoid((height - mean) ** 3 * density, height) / var ** 1.5
        kurt = np.trapezoid((height - mean) ** 4 * density, height) / var ** 2
        return float(skew), float(kurt)

    def hypsometry(self, basin, bins=50):
        """Hypsometric curve of one basin: ``(relative_area, relative_height, HI)``."""
        nodes = self.nodes(basin)
        return hypsometric_curve(self.network.z[nodes], self.network.nodal_area[nodes], bins=bins)

    def to_dataframe(self):
        """The table as a pandas DataFrame indexed by basin label (needs pandas)."""
        import pandas as pd
        return pd.DataFrame(self.table, index=pd.Index(self.ids, name="basin"))

    def summary(self, columns=("area", "relief", "hypsometric_integral", "mean_ksn",
                               "drainage_density", "elongation_ratio", "max_order"), scale=None):
        """A plain-text table of some metrics (``scale``: dict of factors per column, e.g. km² units)."""
        scale = scale or {}
        header = "basin " + " ".join(f"{c:>16s}" for c in columns)
        lines = [header]
        for k, b in enumerate(self.ids):
            vals = [self.table[c][k] * scale.get(c, 1.0) for c in columns]
            lines.append(f"{b:5d} " + " ".join(f"{v:16.4g}" for v in vals))
        return "\n".join(lines)
