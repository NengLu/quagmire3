# %% [markdown]
# # Benchmark 3: catchment delineation against analytic drainage divides
#
# `sp.catchments()` labels every node with the outlet (sink) it drains to, by
# carrying the outlet labels up the steepest-descent tree. Two surfaces have
# divides known exactly:
#
# **A. A corrugated slope.**
#
# - Surface: $h = s\,x + \tfrac{A}{2}\,[1 + \cos(2\pi n y / W)]$ on $[0, L] \times [0, W]$, with $L = 2$, $W = 1$, $n = 4$, $s = 0.05$, $A = 0.05$.
# - Ridges run along $y = kW/n$, and valleys along $y = (k + \tfrac12)W/n$.
# - Only the $n$ valley mouths on $x = 0$ are outlets.
# - Each catchment is the strip between two ridges, of area exactly $LW/n = 0.5$.
#
# **B. "Voronoi" catchments.**
#
# - Surface: $h = \min_k |\mathbf{x} - \mathbf{p}_k|$, with 7 outlets $\mathbf{p}_k$ in $[0,1]^2$.
# - Water runs straight to the nearest outlet, so the catchments are the Voronoi cells of the outlets.
# - Their areas come from a fine raster (4000²).
#
# Discrete pits are filled first (swamp fill, B2): a narrow valley floor that runs
# between the mesh nodes leaves nodes lower than all their neighbours, and their
# water would stop short of the outlet (unlabelled nodes).
#
# Measures:
#
# - each catchment's area against the analytic one;
# - the **misclassified area**: nodes labelled with the wrong outlet, weighted by nodal area, as a fraction of the total. This is the error in the position of the divides.
#
# Compared: the lowest-neighbour (Quagmire) and steepest-neighbour rules (see B1), on jittered meshes of decreasing size.

# %%
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import underworld3 as uw
from benchmark_utils import (hex_points, make_surface, gather, order_of_convergence, print_table, fig_dir)

out = fig_dir()
L, W, n_valleys, s, A_corr = 2.0, 1.0, 4, 0.05, 0.05
outlets = np.array([[0.15, 0.2], [0.5, 0.15], [0.85, 0.3], [0.3, 0.55], [0.7, 0.62], [0.2, 0.88], [0.8, 0.9]])


def corrugated(x, y):
    return s * x + 0.5 * A_corr * (1.0 + np.cos(2.0 * np.pi * n_valleys * y / W))


def voronoi_surface(x, y):
    d = np.hypot(x[..., None] - outlets[:, 0], y[..., None] - outlets[:, 1])
    return d.min(axis=-1)


def voronoi_cell(x, y):
    d = np.hypot(x[..., None] - outlets[:, 0], y[..., None] - outlets[:, 1])
    return d.argmin(axis=-1)


# analytic Voronoi cell areas (fine raster)
n_r = 4000
xr = (np.arange(n_r) + 0.5) / n_r
Xr, Yr = np.meshgrid(xr, xr, indexing="ij")
cells_r = voronoi_cell(Xr, Yr)
voronoi_area = np.bincount(cells_r.ravel(), minlength=len(outlets)) / n_r**2


def points_with_outlets(case, dx):
    if case == "A":
        # rows of the hexagonal lattice through the valley mouths: a multiple of 2n rows
        rows = 2 * n_valleys * max(1, int(round(W / (dx * np.sqrt(3) / 2) / (2 * n_valleys))))
        x, y = hex_points(L, W, (W / rows) / (np.sqrt(3) / 2), jitter=0.5)
        mouths = (x < 1.0e-9) & np.isclose((y * n_valleys / W) % 1.0, 0.5)
        return x, y, mouths
    x, y = hex_points(1.0, 1.0, dx, jitter=0.5)
    keep = np.min(np.hypot(x[:, None] - outlets[:, 0], y[:, None] - outlets[:, 1]), axis=1) > 0.3 * dx
    x, y = np.concatenate((x[keep], outlets[:, 0])), np.concatenate((y[keep], outlets[:, 1]))
    is_outlet = np.zeros(x.size, dtype=bool)
    is_outlet[-len(outlets):] = True
    return x, y, is_outlet


def delineate(case, dx, rule):
    x, y, out_pts = points_with_outlets(case, dx)
    surface = corrugated if case == "A" else voronoi_surface
    sp = make_surface(x, y, out_pts, surface, downhill_neighbours=2, neighbour_rule=rule)
    # discrete pits (a narrow valley floor between mesh nodes) would stop the water short of the
    # outlet: fill them first, as in any real workflow (the swamp fill of B2)
    pits = sp.identify_global_low_points(ref_height=-1.0e300)
    for _ in range(50):
        if sp.identify_global_low_points(ref_height=-1.0e300) == 0:
            break
        sp.low_points_swamp_fill(ref_height=-1.0e300)
    label_var, n_catch = sp.catchments()
    c, label, area = gather(sp, label_var, sp.nodal_area)
    label = np.rint(label).astype(int)
    # analytic catchment of each node, and the outlet each label belongs to
    if case == "A":
        exact = np.floor(c[:, 1] * n_valleys / W).astype(int).clip(0, n_valleys - 1)
        ambiguous = np.isclose((c[:, 1] * n_valleys / W) % 1.0, 0.0) | np.isclose((c[:, 1] * n_valleys / W) % 1.0, 1.0)
        exact_area = np.full(n_valleys, L * W / n_valleys)
        outlet_of = lambda pts: np.floor(pts[:, 1] * n_valleys / W).astype(int)
    else:
        exact = voronoi_cell(c[:, 0], c[:, 1])
        d = np.sort(np.hypot(c[:, 0, None] - outlets[:, 0], c[:, 1, None] - outlets[:, 1]), axis=1)
        ambiguous = d[:, 1] - d[:, 0] < 1.0e-9
        exact_area = voronoi_area
        outlet_of = lambda pts: voronoi_cell(pts[:, 0], pts[:, 1])
    # map each label to the analytic catchment of its sink node
    sink_nodes = [np.where(label == k)[0] for k in range(n_catch)]
    mapping = {}
    for k, nodes in enumerate(sink_nodes):
        if nodes.size:
            lowest = nodes[np.argmin(surface(c[nodes, 0], c[nodes, 1]))]
            mapping[k] = int(outlet_of(c[lowest][None, :])[0])
    mapped = np.array([mapping.get(k, -1) for k in label])
    wrong = (mapped != exact) & ~ambiguous
    misclassified = float(area[wrong].sum() / area.sum())
    areas = np.bincount(mapped[mapped >= 0], weights=area[mapped >= 0], minlength=len(exact_area))
    return {"c": c, "mapped": mapped, "exact": exact, "misclassified": misclassified, "pits": pits,
            "area_err": float(np.max(np.abs(areas / exact_area - 1.0))), "n": n_catch}


# %%
sizes = (0.04, 0.02, 0.01)
rows, conv, fields = [], {}, {}
for case in ("A", "B"):
    for rule in ("height", "slope"):
        errs = []
        for dx in sizes:
            r = delineate(case, dx, rule)
            fields[(case, rule, dx)] = r
            errs.append((r["misclassified"], r["area_err"]))
            rows.append((case, rule, dx, r["pits"], r["n"], f"{r['misclassified']:.4f}", f"{r['area_err']:.4f}"))
        conv[(case, rule)] = np.array(errs)
print_table(("case", "rule", "dx", "pits filled", "catchments", "misclassified area", "max area error (rel)"), rows)
for key, e in conv.items():
    uw.pprint(f"{key}: order of convergence  misclassified {order_of_convergence(sizes, e[:, 0]):.2f}, "
              f"area {order_of_convergence(sizes, np.maximum(e[:, 1], 1e-12)):.2f}")

# %% [markdown]
# ## Figures

# %%
if uw.mpi.rank == 0:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), gridspec_kw={"width_ratios": [1.6, 1]})
    for row, case in enumerate(("A", "B")):
        for col, rule in enumerate(("height", "slope")):
            ax = axes[row, col] if case == "A" else axes[row, col]
            r = fields[(case, rule, 0.02)]
            c = r["c"]
            ax.scatter(c[:, 0], c[:, 1], c=r["mapped"], s=4, cmap="tab10", lw=0, vmin=0, vmax=9)
            bad = (r["mapped"] != r["exact"])
            ax.scatter(c[bad, 0], c[bad, 1], s=10, facecolors="none", edgecolors="k", lw=0.6)
            if case == "A":
                for k in range(n_valleys + 1):
                    ax.axhline(k * W / n_valleys, color="k", lw=0.6, ls="--")
            else:
                ax.contour(Xr[::10, ::10], Yr[::10, ::10], cells_r[::10, ::10], levels=np.arange(len(outlets)) + 0.5,
                           colors="k", linewidths=0.6, linestyles="--")
                ax.plot(outlets[:, 0], outlets[:, 1], "k*", ms=8)
            ax.set_aspect("equal")
            ax.set_title(f"{'Corrugated slope' if case == 'A' else 'Voronoi catchments'}, {rule} rule, dx = 0.02\n"
                         f"misclassified area {r['misclassified']:.3f} (circled nodes; dashed: analytic divides)",
                         fontsize=9)
    fig.savefig(f"{out}/B3_catchments.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for (case, rule), e in conv.items():
        ax.loglog(sizes, e[:, 0], "o-" if rule == "slope" else "s--", label=f"{case}: {rule}")
    ax.set_xlabel("mesh size dx")
    ax.set_ylabel("misclassified area fraction")
    ax.set_title("Catchment divides")
    ax.legend(fontsize=8)
    fig.savefig(f"{out}/B3_convergence.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
