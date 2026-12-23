# %% [markdown]
# # Benchmark 1: flow routing and accumulation against analytic catchment areas
#
# The upstream area $A$ of every node (`sp.upstream_area`, the nodal areas
# accumulated down the flow network) underlies everything else in Quagmire / quagmire3:
# discharge, stream power, sediment flux. This benchmark checks it on three
# surfaces whose flow lines are known exactly (Quinn et al. 1991; Tarboton 1997):
#
# | Surface | Drains to | Area upslope of a contour, per unit contour length |
# |---|---|---|
# | plane $h = 0.1\,x$ on $[0,1]^2$ | the edge $x = 0$ | $a = 1 - x_c$ on the line $x = x_c$ |
# | divergent cone $h = -r$ | the rim $r = 1$ | $a = \rho/2$ on the circle $r = \rho$ |
# | convergent bowl $h = r$ | the centre | $a = (1 - \rho^2)/(2\rho)$ on the circle $r = \rho$ |
#
# **Measures.**
#
# 1. *Conservation.* All area arrives at the sinks (nodes that are their own
#    receiver): $\sum_{\rm sinks} A = $ total area, to round-off, for any routing.
# 2. *Where the flux crosses a contour.* For every edge $i \to j$ of the flow
#    network that crosses the contour ($x = 0.5$ for the plane, $r = 0.6$ for the cone,
#    $r = 0.4$ for the bowl), the flux $A_i\,w_{ij}$ ($w_{ij}$ = routing weight) is placed
#    where the edge crosses. The cumulative flux along the contour is compared
#    with the analytic $\int a\, ds$. The largest gap, as a fraction of the total
#    (a Kolmogorov–Smirnov distance), is 0 when the water crosses where the exact
#    flow lines do. Flow gathered into false channels, or pushed sideways,
#    shows up as steps and offsets. Unlike $A / w$ at single nodes, this needs no
#    "contour width", which is undefined when a node has several receivers.
#
# **Compared.**
#
# - `downhill_neighbours` (receivers per node): 1, 2, 3.
# - Two rules for choosing them:
#     - `neighbour_rule="height"`: the lowest neighbours (Quagmire);
#     - `"slope"`: the steepest, by drop / distance (steepest descent; added to quagmire3 with this benchmark).
# - Meshes:
#     - plane: a hexagonal lattice, unique Delaunay and equal nodal areas;
#     - cone and bowl: concentric rings;
#     - each also jittered by half a cell, as an unstructured mesh.

# %%
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import underworld3 as uw
from benchmark_utils import (hex_points, disc_points, make_surface, gather, sink_conservation,
                             contour_flux, cumulative_flux_distance, order_of_convergence,
                             print_table, fig_dir)

out = fig_dir()
NBINS = 400


def run(name, dx, rule, dn, jitter):
    """Build one surface; return the surface, the contour flux, the analytic flux and the bin centres."""
    if name == "plane":
        x, y = hex_points(1.0, 1.0, dx, jitter)
        sp = make_surface(x, y, x < 1.0e-9, lambda x, y: 0.1 * x, dn, neighbour_rule=rule)
        bins = np.linspace(0.0, 1.0, NBINS + 1)
        flux = contour_flux(sp, lambda c: c[:, 0], lambda c: c[:, 1], 0.5, bins)
        exact = (1.0 - 0.5) * np.diff(bins)
    else:
        x, y = disc_points(1.0, dx, jitter)
        r = np.hypot(x, y)
        bins = np.linspace(-np.pi, np.pi, NBINS + 1)
        theta = lambda c: np.arctan2(c[:, 1], c[:, 0])
        if name == "cone":
            rho = 0.6
            sp = make_surface(x, y, r > 1.0 - 1.0e-9, lambda x, y: -np.hypot(x, y), dn, neighbour_rule=rule)
            flux = contour_flux(sp, lambda c: -np.hypot(c[:, 0], c[:, 1]), theta, -rho, bins)
            exact = 0.5 * rho**2 * np.diff(bins)
        else:
            rho = 0.4
            sp = make_surface(x, y, r < 1.0e-9, lambda x, y: np.hypot(x, y), dn, neighbour_rule=rule)
            flux = contour_flux(sp, lambda c: np.hypot(c[:, 0], c[:, 1]), theta, rho, bins)
            exact = 0.5 * (1.0 - rho**2) * np.diff(bins)
    return sp, flux, exact, 0.5 * (bins[1:] + bins[:-1])


# %% [markdown]
# ## 1. Conservation and the routing rules (dx = 0.025)

# %%
rows, curves = [], {}
for name in ("plane", "cone", "bowl"):
    for jitter in (0.0, 0.5):
        for rule, dn in (("height", 1), ("slope", 1), ("height", 2), ("slope", 2), ("slope", 3)):
            sp, flux, exact, centres = run(name, 0.025, rule, dn, jitter)
            ks = cumulative_flux_distance(flux, exact)
            total = flux.sum() / exact.sum() - 1.0
            rows.append((name, "jittered" if jitter else "regular", rule, dn, f"{sink_conservation(sp):.1e}",
                         f"{total:+.4f}", f"{ks:.3f}"))
            curves[(name, jitter, rule, dn)] = (centres, flux, exact)
print_table(("surface", "mesh", "rule", "receivers", "conservation", "total flux error", "KS distance"), rows)

# %% [markdown]
# The total flux through the contour differs from the analytic one by the area of
# the cells cut by the contour (about half a cell width); conservation at the
# sinks is exact. On the regular plane, one receiver gives exact straight flow
# lines with either rule on the hexagonal lattice. Two receivers push water
# sideways: the second-steepest direction is always the same diagonal (ties are
# broken by a fixed key), so the flow drifts. Three receivers (both diagonals)
# restore the symmetry.

# %% [markdown]
# ## 2. Convergence with the mesh size (jittered meshes)

# %%
sizes = (0.05, 0.025, 0.0125)
conv_rows, conv = [], {}
for name in ("plane", "cone", "bowl"):
    for rule, dn in (("height", 1), ("slope", 1), ("slope", 3)):
        errs = [cumulative_flux_distance(*run(name, dx, rule, dn, 0.5)[1:3]) for dx in sizes]
        conv[(name, rule, dn)] = errs
        conv_rows.append((name, rule, dn, *(f"{e:.3f}" for e in errs),
                          f"{order_of_convergence(sizes, errs):.2f}"))
print_table(("surface", "rule", "receivers", *(f"KS dx={d}" for d in sizes), "order"), conv_rows)

# %% [markdown]
# ## Figures

# %%
# flow-accumulation maps on the jittered plane
maps = {}
for rule, dn in (("height", 1), ("slope", 1), ("slope", 3)):
    sp, *_ = run("plane", 0.025, rule, dn, 0.5)
    maps[(rule, dn)] = gather(sp, sp.upstream_area)

if uw.mpi.rank == 0:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (rule, dn) in zip(axes, maps):
        c, A = maps[(rule, dn)]
        im = ax.tricontourf(c[:, 0], c[:, 1], np.log10(A), levels=np.linspace(-3.5, -0.5, 31), cmap="Blues",
                            extend="both")
        ax.axvline(0.5, color="k", lw=0.8, ls="--")
        ax.set_aspect("equal")
        ax.set_title(f"{rule} rule, {dn} receiver{'s' if dn > 1 else ''}", fontsize=10)
    fig.colorbar(im, ax=axes, label="log10 upstream area (exact: uniform in y at each x)")
    fig.suptitle("Plane h = 0.1 x draining to x = 0, jittered mesh dx = 0.025 (dashed: the contour)")
    fig.savefig(f"{out}/B1_plane_upstream_area.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, name in zip(axes, ("plane", "cone", "bowl")):
        for rule, dn, colour in (("height", 1, "#d95f02"), ("slope", 1, "#7570b3"), ("slope", 3, "#1b9e77")):
            centres, flux, exact = curves[(name, 0.5, rule, dn)]
            ax.plot(centres, np.cumsum(flux), color=colour, lw=1.2,
                    label=f"{rule}, {dn} receiver{'s' if dn > 1 else ''}")
        ax.plot(centres, np.cumsum(exact), "k--", lw=1.5, label="analytic")
        ax.set_xlabel("y" if name == "plane" else "angle θ")
        ax.set_ylabel("cumulative flux across the contour")
        ax.set_title({"plane": "plane, contour x = 0.5", "cone": "cone, contour r = 0.6",
                      "bowl": "bowl, contour r = 0.4"}[name])
        ax.legend(fontsize=8)
    fig.savefig(f"{out}/B1_cumulative_flux.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for (name, rule, dn), errs in conv.items():
        ax.loglog(sizes, errs, "o-" if rule == "slope" else "s--", label=f"{name}: {rule}, {dn}")
    ax.set_xlabel("mesh size dx")
    ax.set_ylabel("KS distance of the contour flux")
    ax.set_title("Convergence (jittered meshes)")
    ax.legend(fontsize=7, ncol=2)
    fig.savefig(f"{out}/B1_convergence.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
