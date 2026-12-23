# %% [markdown]
# # Benchmark 2: filling closed depressions ("water fill") against analytic lake levels
#
# Flow routing needs a surface without closed depressions: every pit must be
# filled up to the level at which its water spills out. quagmire3 has two fills:
#
# * `low_points_swamp_fill` (Quagmire's swamp fill): every closed catchment is
#   raised to the height of its lowest rim node (the spill point), with a tiny
#   gradient towards the spill point so that it drains. This is the exact
#   "fill and spill" answer: a lake whose surface is the spill level.
# * `low_points_local_patch_fill`: a local smoothing that lifts each pit part of the
#   way to its neighbours. Quick, but it does not produce the lake (it is not
#   meant to; shown for comparison).
#
# Analytic lakes:
#
# **A. A pit on a slope.** $h = 0.1x - D\exp(-[(x-x_0)^2 + (y-y_0)^2]/\sigma^2)$ on
# $[0,1]^2$, draining to $x = 0$ ($D = 0.05$, $\sigma = 0.15$, $(x_0, y_0) = (0.6, 0.5)$).
# The water spills over the saddle downslope of the pit, on the line $y = y_0$,
# where $\partial h/\partial x = 0$ and $\partial^2 h/\partial x^2 < 0$ (a 1-D root).
# The lake level is $h_{\rm spill} = h(x_s, y_0)$.
#
# **B. A breached crater.** $h = H\exp(-(r - r_0)^2/w^2)\,[1 - c\exp(-\theta^2/\theta_w^2)]$
# on $[-1,1]^2$, draining to all edges ($H = 1$, $r_0 = 0.5$, $w = 0.2$, $c = 0.4$,
# $\theta_w = 0.3$). The rim crest is at $r = r_0$ for every $\theta$; its lowest point
# is the notch at $\theta = 0$. So the lake level is exactly $H(1 - c) = 0.6$.
#
# In both cases the lake is the connected region below $h_{\rm spill}$ that holds
# the pit. Its area and volume $\int (h_{\rm spill} - h)\,dA$ come from the
# analytic surface on a fine raster (4000²).
#
# Measures: lake level (the highest filled node in the lake), lake area (nodes
# raised), lake volume $\sum (h_{\rm filled} - h) A_{\rm node}$, pits left.

# %%
import numpy as np
from scipy import ndimage, optimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import underworld3 as uw
from benchmark_utils import (hex_points, make_surface, gather, order_of_convergence, print_table, fig_dir)

out = fig_dir()

D, sigma, x0, y0 = 0.05, 0.15, 0.6, 0.5
H, r0, wr, c_notch, theta_w = 1.0, 0.5, 0.2, 0.4, 0.3


def pit_on_slope(x, y):
    return 0.1 * x - D * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / sigma**2)


def crater(x, y):
    r = np.hypot(x, y)
    theta = np.arctan2(y, x)
    return H * np.exp(-((r - r0) ** 2) / wr**2) * (1.0 - c_notch * np.exp(-theta**2 / theta_w**2))


# %% [markdown]
# ## Analytic lakes

# %%
def spill_level_slope():
    dhdx = lambda x: 0.1 + D * 2.0 * (x - x0) / sigma**2 * np.exp(-((x - x0) ** 2) / sigma**2)
    # the saddle: dh/dx = 0 with h a maximum along x, between the outlet and the pit
    xs = np.linspace(0.0, x0, 20001)
    f = dhdx(xs)
    roots = [optimize.brentq(dhdx, xs[i], xs[i + 1]) for i in range(len(xs) - 1) if f[i] * f[i + 1] < 0]
    saddle = min(roots)                       # the further root downslope is the maximum
    return pit_on_slope(saddle, y0), saddle


def lake(height, level, extent, seed_point, n=4000):
    """Area and volume of the connected region below ``level`` that contains ``seed_point``."""
    (a0, a1), (b0, b1) = extent
    xs = np.linspace(a0, a1, n)
    ys = np.linspace(b0, b1, n)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    h = height(X, Y)
    # just under the level: at the spill level itself the lake touches the slope beyond
    # the saddle in one point, which a raster would turn into a leak
    labels, _ = ndimage.label(h < level - 1.0e-9)
    i = np.argmin(np.abs(xs - seed_point[0]))
    j = np.argmin(np.abs(ys - seed_point[1]))
    region = labels == labels[i, j]
    cell = (xs[1] - xs[0]) * (ys[1] - ys[0])
    return region.sum() * cell, float(np.sum((level - h)[region]) * cell)


level_A, saddle_A = spill_level_slope()
area_A, volume_A = lake(pit_on_slope, level_A, ((0.0, 1.0), (0.0, 1.0)), (x0, y0))
level_B = H * (1.0 - c_notch)
area_B, volume_B = lake(crater, level_B, ((-1.0, 1.0), (-1.0, 1.0)), (0.0, 0.0))
uw.pprint(f"A (pit on a slope): saddle x = {saddle_A:.5f}, level = {level_A:.6f}, "
          f"area = {area_A:.5f}, volume = {volume_A:.4e}")
uw.pprint(f"B (breached crater): level = {level_B:.6f}, area = {area_B:.5f}, volume = {volume_B:.4e}")

# %% [markdown]
# ## quagmire3 fills on meshes of decreasing size (jittered hexagonal lattices)

# %%
def fill(case, dx, method):
    if case == "A":
        x, y = hex_points(1.0, 1.0, dx, jitter=0.5)
        sp = make_surface(x, y, x < 1.0e-9, pit_on_slope)
    else:
        x, y = hex_points(2.0, 2.0, dx, jitter=0.5)
        x, y = x - 1.0, y - 1.0
        edge = (np.abs(x) > 1.0 - 1.0e-9) | (np.abs(y) > 1.0 - 1.0e-9)
        sp = make_surface(x, y, edge, crater)
    h0 = sp._graph_values(sp.topography).copy()
    pits0 = sp.identify_global_low_points(ref_height=-1.0e300)
    if method == "swamp":
        for _ in range(50):
            if sp.identify_global_low_points(ref_height=-1.0e300) == 0:
                break
            sp.low_points_swamp_fill(ref_height=-1.0e300)
    else:
        sp.low_points_local_patch_fill(its=10, smoothing_steps=1, ref_height=-1.0e300, fraction=0.5)
    pits = sp.identify_global_low_points(ref_height=-1.0e300)
    c, h, h_orig, area = gather(sp, sp.topography, h0, sp.nodal_area)
    raised = h - h_orig > 1.0e-9
    level = float(h[raised].max()) if raised.any() else np.nan
    return {"pits0": pits0, "pits": pits, "level": level, "area": float(area[raised].sum()),
            "volume": float(np.sum((h - h_orig)[raised] * area[raised])), "c": c, "h": h, "h0": h_orig}


sizes = (0.04, 0.02, 0.01)
rows, conv, fields = [], {}, {}
for case, (level, area, volume) in (("A", (level_A, area_A, volume_A)), ("B", (level_B, area_B, volume_B))):
    for method in ("swamp", "patch"):
        errs = []
        for dx in sizes:
            r = fill(case, dx, method)
            fields[(case, method, dx)] = r
            e_level = r["level"] - level
            e_area = r["area"] / area - 1.0
            e_vol = r["volume"] / volume - 1.0
            errs.append((abs(e_level), abs(e_area), abs(e_vol)))
            rows.append((case, method, dx, r["pits0"], r["pits"], f"{e_level:+.2e}", f"{e_area:+.3f}",
                         f"{e_vol:+.3f}"))
        conv[(case, method)] = np.array(errs)
print_table(("lake", "fill", "dx", "pits before", "pits after", "level error", "area error (rel)",
             "volume error (rel)"), rows)

for case in ("A", "B"):
    e = conv[(case, "swamp")]
    uw.pprint(f"swamp fill, lake {case}: order of convergence  level {order_of_convergence(sizes, e[:, 0]):.2f}, "
              f"area {order_of_convergence(sizes, e[:, 1]):.2f}, volume {order_of_convergence(sizes, e[:, 2]):.2f}")

# %% [markdown]
# ## Figures

# %%
if uw.mpi.rank == 0:
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for row, (case, level, extent) in enumerate((("A", level_A, (0, 1, 0, 1)), ("B", level_B, (-1, 1, -1, 1)))):
        r = fields[(case, "swamp", 0.01)]
        c, h, h0 = r["c"], r["h"], r["h0"]
        depth = h - h0
        ax = axes[row, 0]
        im = ax.tricontourf(c[:, 0], c[:, 1], h0, levels=40, cmap="terrain")
        ax.tricontour(c[:, 0], c[:, 1], h0, levels=[level], colors="k", linewidths=1.2)
        fig.colorbar(im, ax=ax, label="h")
        ax.set_title(f"Lake {case}: surface, analytic lake shore (black)", fontsize=10)
        ax = axes[row, 1]
        im = ax.tricontourf(c[:, 0], c[:, 1], np.maximum(depth, 0.0),
                            levels=np.linspace(1.0e-6, max(depth.max(), 2.0e-6), 30), cmap="Blues")
        ax.tricontour(c[:, 0], c[:, 1], h0, levels=[level], colors="k", linewidths=1.0)
        fig.colorbar(im, ax=ax, label="water depth (swamp fill)")
        ax.set_title("Swamp fill, dx = 0.01: lake depth", fontsize=10)
        for ax_ in axes[row, :2]:
            ax_.set_aspect("equal")
            ax_.set_xlim(extent[0], extent[1])
            ax_.set_ylim(extent[2], extent[3])
        ax = axes[row, 2]
        if case == "A":
            sel = np.abs(c[:, 1] - y0) < 0.006
            xs = c[sel, 0]
            ax.set_xlabel("x (section y = 0.5)")
        else:
            sel = np.abs(c[:, 1]) < 0.012
            xs = c[sel, 0]
            ax.set_xlabel("x (section y = 0, through the notch)")
        order = np.argsort(xs)
        ax.plot(xs[order], h0[sel][order], "k-", lw=1, label="surface")
        ax.plot(xs[order], h[sel][order], "b-", lw=1.5, label="swamp fill")
        rp = fields[(case, "patch", 0.01)]
        selp = np.abs(rp["c"][:, 1] - (y0 if case == "A" else 0.0)) < (0.006 if case == "A" else 0.012)
        op = np.argsort(rp["c"][selp, 0])
        ax.plot(rp["c"][selp, 0][op], rp["h"][selp][op], "--", color="#d95f02", lw=1.2, label="patch fill")
        ax.axhline(level, color="0.5", ls=":", label="analytic lake level")
        ax.set_ylabel("h")
        ax.legend(fontsize=8)
        ax.set_title("Section", fontsize=10)
    fig.savefig(f"{out}/B2_lakes.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for case, marker in (("A", "o"), ("B", "s")):
        e = conv[(case, "swamp")]
        ax.loglog(sizes, e[:, 0], marker + "-", label=f"{case}: level")
        ax.loglog(sizes, e[:, 1], marker + "--", label=f"{case}: area")
        ax.loglog(sizes, e[:, 2], marker + ":", label=f"{case}: volume")
    ax.set_xlabel("mesh size dx")
    ax.set_ylabel("error (level: absolute; area, volume: relative)")
    ax.set_title("Swamp fill against the analytic lakes")
    ax.legend(fontsize=7, ncol=2)
    fig.savefig(f"{out}/B2_convergence.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
