"""Line plots of the analyses: long profiles, chi plots, slope–area, hypsometry, sediment budgets (serial).

* :func:`plot_profiles`, :func:`plot_chi_profiles`: long profiles of
  :class:`~quagmire3.analysis.Channel` objects, against flow distance or :math:`\\chi`;
* :func:`plot_slope_area`, :func:`plot_theta_sensitivity`: of a
  :class:`~quagmire3.analysis.RiverNetwork`;
* :func:`plot_hypsometry`: of :class:`~quagmire3.analysis.Basins`;
* :func:`plot_sediment_budget`: of a :class:`~quagmire3.analysis.SedimentBudget`.
"""

import numpy as np

from .maps import _ax

__all__ = ["plot_profiles", "plot_chi_profiles", "plot_slope_area", "plot_theta_sensitivity",
           "plot_hypsometry", "plot_sediment_budget"]


def plot_profiles(channels, ax=None, x="distance", color="k", scale=1.0, colorby=None, cmap="RdYlBu_r",
                  vmin=None, vmax=None, lw=1.0, label=None):
    """Long profiles :math:`z(x)` of channels; ``x`` = ``"distance"`` (to the outlet) or ``"chi"``.

    ``colorby="ksn"`` colours the nodes by their regression :math:`k_{sn}`.
    """
    ax = _ax(ax, figsize=(7, 4))
    if not isinstance(channels, (list, tuple)):
        channels = [channels]
    sc = None
    for k, ch in enumerate(channels):
        xs = ch.distance * scale if x == "distance" else ch.chi
        ax.plot(xs, ch.z, color=color, lw=lw, label=label if k == 0 else None)
        if colorby == "ksn":
            sc = ax.scatter(xs, ch.z, c=ch.ksn, s=8, cmap=cmap, vmin=vmin, vmax=vmax, zorder=3)
    ax.set_xlabel("flow distance to outlet" if x == "distance" else r"$\chi$")
    ax.set_ylabel("elevation")
    if sc is not None:
        ax.figure.colorbar(sc, ax=ax, label=r"$k_{sn}$")
    return ax


def plot_chi_profiles(network, basin=0, ax=None, min_length=0.0):
    r""":math:`z(\chi)` of every channel of a basin (grey) and its trunk (black)."""
    ax = _ax(ax, figsize=(6, 4))
    streams = network.streams(basin=basin, min_length=min_length)
    for ch in streams[1:]:
        ax.plot(ch.chi, ch.z, color="0.6", lw=0.7)
    if streams:
        ax.plot(streams[0].chi, streams[0].z, color="k", lw=1.5, label="trunk")
    ax.set_xlabel(rf"$\chi$ ($\theta_{{ref}}$ = {network.theta_value:g})")
    ax.set_ylabel("elevation")
    ax.set_xlim(left=0)
    return ax


def plot_slope_area(network, basin=None, ax=None, bins=20):
    """Slope against drainage area of the channel nodes, binned medians and the power-law fit."""
    ax = _ax(ax, figsize=(5, 4))
    sa = network.slope_area(basin=basin, bins=bins)
    ax.loglog(sa["A"], sa["S"], ".", color="0.7", ms=2, label="channel nodes")
    ax.loglog(sa["A_bin"], sa["S_bin"], "o", color="k", ms=4, label="binned median")
    A = np.logspace(np.log10(sa["A"].min()), np.log10(sa["A"].max()), 20)
    ax.loglog(A, sa["ks"] * A ** -sa["theta"], "r-",
              label=rf"$S = {sa['ks']:.3g}\,A^{{-{sa['theta']:.3f}}}$")
    ax.set_xlabel("drainage area $A$")
    ax.set_ylabel("channel slope $S$")
    ax.legend(fontsize=8)
    return sa


def plot_theta_sensitivity(thetas, r2, ax=None, best=None):
    r""":math:`R^2` of :math:`z(\chi)` against :math:`\theta_{\mathrm{ref}}`."""
    ax = _ax(ax, figsize=(5, 3.5))
    ax.plot(thetas, r2, "k-")
    best = thetas[np.argmax(r2)] if best is None else best
    ax.axvline(best, color="r", ls="--", label=rf"best $\theta$ = {best:.2f}")
    ax.set_xlabel(r"$\theta_{\mathrm{ref}}$")
    ax.set_ylabel(r"$R^2$ of $z(\chi)$")
    ax.legend()
    return ax


def plot_hypsometry(basins, ids=None, ax=None):
    """Hypsometric curves of some basins (default: all kept)."""
    ax = _ax(ax, figsize=(4.5, 4.5))
    ids = basins.ids if ids is None else ids
    for b in ids:
        area, height, hi = basins.hypsometry(b)
        ax.plot(area, height, label=f"basin {b}: HI = {hi:.2f}")
    ax.plot([0, 1], [1, 0], color="0.7", ls=":", lw=1)
    ax.set_xlabel("relative area $a/A$")
    ax.set_ylabel("relative height $h/H$")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7)
    return ax


def plot_sediment_budget(budget, ax=None, time_scale=1.0, volume_scale=1.0, time_label="time",
                         volume_label="volume"):
    """Eroded, deposited and exported volumes against time, with the time-integrated rates if recorded."""
    ax = _ax(ax, figsize=(6, 4))
    v = budget.volumes()
    t = v["time"] * time_scale
    ax.plot(t, v["eroded"] * volume_scale, "-", color="tab:red", label="eroded (topography)")
    ax.plot(t, v["deposited"] * volume_scale, "-", color="tab:blue", label="deposited (topography)")
    ax.plot(t, v["exported"] * volume_scale, "-", color="k", label="exported (topography)")
    rates = budget.rates()
    if rates["time"].size > 1:
        i = budget.integrated_rates()
        ti = i["time"] * time_scale
        ax.plot(ti, i["production"] * volume_scale, "o", mfc="none", color="tab:red", ms=4,
                label=r"$\int \sum E a\, dt$")
        ax.plot(ti, i["deposition"] * volume_scale, "o", mfc="none", color="tab:blue", ms=4,
                label=r"$\int \sum D a\, dt$")
        ax.plot(ti, i["export"] * volume_scale, "o", mfc="none", color="k", ms=4,
                label=r"$\int Q_s^{\mathrm{out}} dt$")
    ax.set_xlabel(time_label)
    ax.set_ylabel(volume_label)
    ax.legend(fontsize=7)
    return ax
