# %% [markdown]
# # Benchmark 1.2: one, two or three downhill neighbours
#
# Quagmire/quagmire3 can share each node's water between its $N$ lowest (or steepest)
# neighbours, weighted by $S_k^{1/2}$ (`downhill_neighbours = N`). $N = 1$ is
# single-flow-direction routing (SFD, D8-like); $N > 1$ is multiple-flow-direction
# routing (MFD). This benchmark compares $N = 1, 2, 3$ in three ways.
#
# 1. **Drainage pattern** on Quagmire's crenulated sombrero (the surface of
#    Quagmire's *T2.1-Multiple-Downhill-Pathways*), in the style of the Quagmire
#    documentation:
#     - the upstream area, coloured by catchment;
#     - the *fuzzy catchments* of five outlet sectors on the rim.
# 2. **Against an analytic catchment.** On the cone $h = 1 - r$ the flow lines are
#    radial, so the region draining through a rim sector
#    $|\theta - \theta_k| < \delta$ is exactly the wedge with the same angles. The
#    *drainage fraction* $f_k$ (the share of a node's water that leaves through
#    sector $k$) is compared with the indicator $\chi_k$ of the wedge.
# 3. **Landscape evolution** in the style of the goSPL flow-direction comparison
#    (Salles et al.). A dome with a corrugated piedmont is eroded for 100 kyr by
#    stream power, with SFD and MFD routing. The figures show:
#     - the final relief;
#     - the flow accumulation at 20 and 50 kyr;
#     - the cumulative erosion.
#
#    The check is the sediment budget: the volume eroded equals the sediment that
#    reached the sinks, to round-off, for every $N$.
#
# **Drainage fraction.** Water leaves at the first rim node it reaches. Away
# from the rim, $f_i = \sum_k w_{ik} f_{r_k(i)}$, that is $f = \mathbf{D}^{T} f$
# (`benchmark_utils.drainage_fraction`). With one receiver $f_k$ is 0 or 1: the
# ordinary catchment. With several it spreads across the divides.
#
# **Error measures.**
#
# - $E = \sum_k \int |f_k - \chi_k|\,dA \,/\, \sum_k \int \chi_k\,dA$: the area misrouted, relative to the area of the wedges.
# - The width of the band of misrouted area along the divides: $w = \sum_k \int |f_k - \chi_k|\,dA$ divided by the total length of the wedge edges (10), shown also in mesh cells, $w/\Delta x$.

# %%
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm

import underworld3 as uw
from benchmark_utils import (disc_points, make_surface, gather, drainage_fraction, raster_rgb,
                             order_of_convergence, print_table, fig_dir)     # also puts quagmire3 on the path
from quagmire3 import ErosionDepositionPrecipitation
from mpi4py import MPI

out = fig_dir()
NEIGHBOURS = (1, 2, 3)
PALETTE = np.array([[0.23, 0.80, 0.25], [0.95, 0.55, 0.15], [0.90, 0.20, 0.20],
                    [0.50, 0.50, 0.50], [0.25, 0.35, 0.90]])        # green, orange, red, grey, blue


def global_sum(value):
    return uw.mpi.comm.allreduce(float(value)) if uw.mpi.size > 1 else float(value)


def sector_fractions(sp, centres, half_width, R):
    """Drainage fraction of each rim sector (graph-local arrays) and the rim mask."""
    coords = np.asarray(sp.coords)
    rim = np.hypot(coords[:, 0], coords[:, 1]) > R * (1.0 - 1.0e-9)
    theta = np.arctan2(coords[:, 1], coords[:, 0])
    fractions = []
    for centre in centres:
        in_sector = np.abs(np.angle(np.exp(1j * (theta - centre)))) < half_width
        fractions.append(drainage_fraction(sp, rim & in_sector, rim))
    return fractions


# %% [markdown]
# ## 1. The crenulated sombrero (Quagmire Ex4)
#
# $h = e^{-0.025 r^4} + 0.25\,(0.2 r)^4 \cos^2(5\theta + 0.5) + 0.5\,(1 - 0.2 r)$ on a
# disc of radius 5. The whole rim is an outflow, with ten valleys reaching it.
# Lowest-neighbour rule (Quagmire). Five outlet sectors are chosen, one in every
# other valley.

# %%
R_s = 5.0


def sombrero(x, y):
    r, theta = np.hypot(x, y), np.arctan2(y, x) + 0.1
    return np.exp(-0.025 * r**4) + 0.25 * (0.2 * r) ** 4 * np.cos(5.0 * theta) ** 2 + 0.5 * (1.0 - 0.2 * r)


xs_, ys_ = disc_points(R_s, 0.04, jitter=0.5)
valleys = np.pi / 10.0 - 0.1 + 2.0 * np.pi * np.arange(5) / 5.0        # cos(5 theta') = 0, every other valley
sombrero_maps, sombrero_rows = {}, []
for N in NEIGHBOURS:
    sp = make_surface(xs_, ys_, np.hypot(xs_, ys_) > R_s * (1 - 1e-9), sombrero, downhill_neighbours=N)
    label, n_catchments = sp.catchments()
    fractions = sector_fractions(sp, valleys, 0.12, R_s)
    c, A, lab, *f = gather(sp, sp.upstream_area, label, *fractions)
    sombrero_maps[N] = (c, A, np.rint(lab).astype(int), np.array(f))
    rain = np.array([global_sum(np.sum((fk * sp.area)[sp._owned])) for fk in fractions])
    total = global_sum(np.sum(np.asarray(sp.area)[sp._owned]))
    sombrero_rows.append((N, n_catchments, *(f"{v / total:.4f}" for v in rain)))
print_table(("N", "catchments", *(f"area to sector {k}" for k in range(5))), sombrero_rows)

# %% [markdown]
# With one neighbour the fuzzy catchments are ordinary catchments. With two or
# three, water from a node is shared between valleys, so each sector drains a
# fan: a core where $f \approx 1$, fringed by nodes that send it a fraction.

# %% [markdown]
# ## 2. Against the analytic wedge catchments of a cone
#
# $h = 1 - r$ on the unit disc. Five rim sectors of half-width $\delta = 0.2$ rad.
# Exact answer: $f_k = \chi_k$, the wedge $|\theta - \theta_k| < \delta$, with total area
# $5\delta$.

# %%
cone_centres = np.pi / 2 + 2.0 * np.pi * np.arange(5) / 5.0
delta = 0.2


def cone_error(dx, N, rule, jitter):
    x, y = disc_points(1.0, dx, jitter)
    sp = make_surface(x, y, np.hypot(x, y) > 1 - 1e-9, lambda x, y: 1.0 - np.hypot(x, y),
                      downhill_neighbours=N, neighbour_rule=rule)
    fractions = sector_fractions(sp, cone_centres, delta, 1.0)
    theta = np.arctan2(sp.coords[:, 1], sp.coords[:, 0])
    area = np.asarray(sp.area)
    misrouted, wedge, captured = 0.0, 0.0, 0.0
    for centre, f in zip(cone_centres, fractions):
        chi = (np.abs(np.angle(np.exp(1j * (theta - centre)))) < delta).astype(float)
        misrouted += np.sum((np.abs(f - chi) * area)[sp._owned])
        wedge += np.sum((chi * area)[sp._owned])
        captured += np.sum((f * area)[sp._owned])
    misrouted, wedge, captured = global_sum(misrouted), global_sum(wedge), global_sum(captured)
    return misrouted / wedge, captured / wedge - 1.0, sp, fractions


rows, cone_maps = [], {}
for jitter in (0.0, 0.5):
    for N in NEIGHBOURS:
        for rule in ("height", "slope"):
            E, captured, sp, fractions = cone_error(0.02, N, rule, jitter)
            rows.append(("jittered" if jitter else "rings", N, rule, f"{E:.3f}", f"{captured:+.4f}"))
            if jitter:
                cone_maps[(N, rule)] = gather(sp, *fractions)
print_table(("mesh", "N", "rule", "misrouted area E", "captured area error"), rows)

sizes = (0.04, 0.02, 0.01)
conv_rows, conv = [], {}
for N in NEIGHBOURS:
    for rule in ("height", "slope"):
        errs = [cone_error(dx, N, rule, 0.5)[0] for dx in sizes]
        conv[(N, rule)] = errs
        band = [e * 5 * delta / 10.0 / dx for e, dx in zip(errs, sizes)]       # w / dx
        conv_rows.append((N, rule, *(f"{e:.3f}" for e in errs), f"{order_of_convergence(sizes, errs):.2f}",
                          *(f"{b:.1f}" for b in band)))
print_table(("N", "rule", *(f"E dx={d}" for d in sizes), "order", *(f"w/dx dx={d}" for d in sizes)), conv_rows)

# %% [markdown]
# **Area captured.** On the jittered meshes, the water through each sector adds up to the wedge area within
# a few percent for every $N$ (about one rim cell). With one receiver and the lowest-neighbour rule on the
# concentric rings, it is short by 24 %: on the rings the lowest neighbour is often a farther, oblique
# node, so the flow paths spiral and the wedges rotate. The steepest-neighbour rule removes most of this.
#
# **Where the area comes from.**
#
# - **One receiver, steepest rule:** sharp catchments. Their divides wander by 1–2 cells.
# - **Two or three receivers:** the divides are smeared over a band 1–2.5 cells wide.
#
# **Convergence.** $E$ converges slowly for every $N$: order 0.2–0.4 here, with the band width growing in cells
# as $\Delta x$ falls. A path routed between random neighbours drifts sideways like a random walk, by
# $\sim\sqrt{L\,\Delta x}$ after a length $L$.
#
# **In short:** MFD routing represents divergent flow, but it does not sharpen the location of a divide; the
# steepest-neighbour rule with one receiver gives the best divides.

# %% [markdown]
# ## 3. Landscape evolution with SFD and MFD routing (after goSPL)
#
# **Initial surface.** On a disc of radius 100 km:
#
# - a 900 m dome, $450\,[1 - \tanh((r/R - 0.42)/0.08)]$ m;
# - a piedmont sloping 300 m to the rim;
# - 16 radial valleys cut into the outer half of the piedmont, to half its height;
# - 1 m of random noise.
#
# **Erosion law.** $E = K (PA)^{1/2} S$ with $P = 1$ m/yr and $K = 10^{-5}$ yr$^{-1/2}$,
# the downstream slope (B4), no deposition and no uplift, for 100 kyr. The rim
# is a fixed base level. Steps are half of `estimate_dt()`.
#
# **Sediment budget.** At the end of each step, `sediment_flux` holds the flux
# from the mid-point rates that made the step. So $\sum_{\rm steps} \Delta t
# \sum_{\rm sinks} Q_s$ must equal the eroded volume $\sum (h_0 - h)\,A_{\rm node}$
# to round-off.

# %%
R_d = 100.0e3
K_d, P_d, T_end, snapshots = 1.0e-5, 1.0, 100.0e3, (20.0e3, 50.0e3)


def dome(x, y, seed=3):
    r, theta = np.hypot(x, y) / R_d, np.arctan2(y, x)
    plateau = 450.0 * (1.0 - np.tanh((r - 0.42) / 0.08))
    piedmont = 300.0 * (1.0 - r)
    valleys = 0.5 * piedmont * np.where(r > 0.5, np.sin(np.pi * (r - 0.5) / 0.5), 0.0) * 0.5 * (1.0 + np.cos(16.0 * theta))
    noise = np.random.default_rng(seed).random(np.size(x)) * (r < 0.999)
    return plateau + piedmont - valleys + noise


xd, yd = disc_points(R_d, 1000.0, jitter=0.5)
evolution, budget_rows = {}, []
for N in NEIGHBOURS:
    sp = make_surface(xd, yd, np.hypot(xd, yd) > R_d * (1 - 1e-9), dome, downhill_neighbours=N,
                      neighbour_rule="slope")
    for _ in range(50):                                      # remove noise pits before routing
        if sp.identify_global_low_points(ref_height=-1.0e300) == 0:
            break
        sp.low_points_swamp_fill(ref_height=-1.0e300)
    ed = ErosionDepositionPrecipitation(sp, precipitation=P_d, m=0.5, n=1.0, d=0.0, erodibility=K_d,
                                        slope="downstream")
    h0 = sp._graph_values(sp.topography).copy()
    t, steps, delivered, frames = 0.0, 0, 0.0, {}
    stops = sorted(snapshots) + [T_end]
    while t < T_end - 1.0e-6:
        next_stop = min(s for s in stops if s > t + 1.0e-6)
        dt = min(0.5 * ed.estimate_dt(), next_stop - t)
        ed.solve(timestep=dt)
        t += dt
        steps += 1
        qs = sp._graph_values(ed.sediment_flux)
        sinks = sp._owned[sp.down_neighbour[1][sp._owned] == sp._owned]
        delivered += dt * global_sum(np.sum(qs[sinks]))
        if any(abs(t - s) < 1.0e-6 for s in snapshots):
            frames[round(t)] = gather(sp, ed.discharge)[1]
    h = sp._graph_values(sp.topography)
    eroded = global_sum(np.sum(((h0 - h) * sp.area)[sp._owned]))
    c, h_end, h_start, Q = gather(sp, sp.topography, h0, ed.discharge)
    evolution[N] = {"c": c, "h": h_end, "h0": h_start, "Q": Q, "frames": frames}
    channel = np.mean(Q > 1.0e8)
    budget_rows.append((N, steps, f"{eroded:.4e}", f"{delivered:.4e}", f"{delivered / eroded - 1.0:+.1e}",
                        f"{np.max(h_start - h_end):.0f}", f"{np.mean(h_start - h_end):.1f}", f"{channel:.3f}"))
print_table(("N", "steps", "eroded volume (m3)", "sediment to sinks (m3)", "budget error",
             "max erosion (m)", "mean erosion (m)", "area with PA > 1e8 m3/yr"), budget_rows)

# %% [markdown]
# **Sediment budget.** It closes to round-off for every $N$.
#
# **SFD.** The water gathers into narrow, branching channels, including many
# parallel channels on the smooth piedmont. Incision is concentrated in the
# channels: the largest maximum erosion, 568 m.
#
# **MFD.** The discharge is spread over a wide band around each valley, so
# hillslopes carry $10^7$ m³/yr instead of $10^6$. Fewer, wider valleys form, and
# the incision is less concentrated: maximum 445 m with two receivers, 547 m with
# three.
#
# **Total erosion.** With the steepest-receiver bed slope (the quagmire3 default), the
# total eroded volume is 4–7 % *larger* with MFD, because more of the landscape
# carries enough discharge to erode.
#
# With the routing-weighted slope (`downstream_slope("weighted")`) MFD eroded
# about 10 % less instead. That difference comes from the 20–30 % low bias of the
# weighted slope (B5), not from the routing. Comparisons of SFD and MFD totals
# depend on which slope is used.

# %% [markdown]
# ## Figures

# %%
if uw.mpi.rank == 0:
    # --- Quagmire-style: upstream area by catchment (top), fuzzy catchments of five sectors (bottom)
    inside = lambda x, y: np.hypot(x, y) <= R_s
    ext = (-R_s, R_s, -R_s, R_s)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for col, N in enumerate(NEIGHBOURS):
        c, A, lab, f = sombrero_maps[N]
        # colour each catchment by the angle of its outlet (the node with the largest area)
        outlet_angle = np.zeros(lab.max() + 1)
        for k in np.unique(lab[lab >= 0]):
            nodes = np.where(lab == k)[0]
            sink = nodes[np.argmax(A[nodes])]
            outlet_angle[k] = np.arctan2(c[sink, 1], c[sink, 0])
        colour = PALETTE[(np.floor((outlet_angle[np.maximum(lab, 0)] + np.pi) / (2 * np.pi) * 20).astype(int)) % 5]
        logA = np.log10(A)
        weight = np.clip((logA - np.percentile(logA, 20)) / (np.percentile(logA, 99.9) - np.percentile(logA, 20)), 0, 1)
        axes[0, col].imshow(raster_rgb(c, colour, weight**1.5, ext, 700, inside), extent=ext, origin="lower")
        axes[1, col].imshow(raster_rgb(c, PALETTE, f, ext, 700, inside), extent=ext, origin="lower")
        for row in (0, 1):
            ax = axes[row, col]
            ax.add_patch(plt.Circle((0, 0), R_s, fill=False, lw=2))
            ax.set_xlim(-R_s * 1.02, R_s * 1.02)
            ax.set_ylim(-R_s * 1.02, R_s * 1.02)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.text(-R_s, R_s * 0.95, "(" + "ABCDEF"[2 * col + row] + ")", fontsize=13)
        axes[1, col].set_title(f"{['One', 'Two', 'Three'][col]} neighbour{'s' if N > 1 else ''}", y=-0.08)
    fig.suptitle("Crenulated sombrero: upstream area coloured by catchment (top); "
                 "share of each node's water leaving through five rim sectors (bottom)", fontsize=11)
    fig.savefig(f"{out}/B1.2_sombrero_neighbours.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- cone: fuzzy catchments against the analytic wedges, and convergence
    fig, axes = plt.subplots(1, 5, figsize=(24, 5), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.3], "wspace": 0.32})
    for ax, (N, rule) in zip(axes, ((1, "height"), (1, "slope"), (2, "slope"), (3, "slope"))):
        c, *f = cone_maps[(N, rule)]
        ax.imshow(raster_rgb(c, PALETTE, np.array(f), (-1, 1, -1, 1), 600, lambda x, y: np.hypot(x, y) <= 1),
                  extent=(-1, 1, -1, 1), origin="lower")
        for centre in cone_centres:
            for edge in (centre - delta, centre + delta):
                ax.plot([0, np.cos(edge)], [0, np.sin(edge)], "k--", lw=0.6)
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, lw=1.5))
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"N = {N}, {rule} rule", fontsize=11)
    ax = axes[4]
    for (N, rule), errs in conv.items():
        ax.loglog(sizes, errs, "o-" if rule == "slope" else "s--", label=f"N = {N}, {rule}")
    ax.loglog(sizes, np.sqrt(np.array(sizes) / sizes[0]) * conv[(3, "slope")][0], "k-.", lw=0.8, label="order 1/2")
    ax.set_xlabel("mesh size dx")
    ax.set_ylabel("misrouted area / wedge area")
    ax.set_title("Convergence (jittered meshes)", fontsize=11)
    ax.legend(fontsize=7, ncol=2)
    fig.suptitle("Cone h = 1 - r, jittered mesh dx = 0.02: share of each node's water leaving through five rim "
                 "sectors (dashed: the analytic wedge catchments)", fontsize=11)
    fig.savefig(f"{out}/B1.2_cone_wedges.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- goSPL-style landscape evolution (quarter of the disc)
    terrain = LinearSegmentedColormap.from_list(
        "dome", [(0.0, "#2e8b3a"), (0.12, "#4fae4a"), (0.2, "#a6cf5a"), (0.3, "#f0e08a"), (0.55, "#f2b45a"),
                 (1.0, "#cf6d1a")])
    erosion_map = LinearSegmentedColormap.from_list("ero", ["#ffffff", "#f6c9a0", "#e0602a", "#8b1a0a", "#4a0000"])
    flow_map = LinearSegmentedColormap.from_list("flow", ["#ffffff", "#dcdaf5", "#8f8be6", "#3d3fd9", "#0b1fa8"])
    quarter = lambda x, y: (x >= 0) & (y >= 0) & (np.hypot(x, y) <= R_d / 1e3)
    qext = (0, R_d / 1e3, 0, R_d / 1e3)
    hmax = max(e["h0"].max() for e in evolution.values())

    def field_image(ax, c, values, cmap, norm, full=False):
        c = c / 1e3
        ext = (-R_d / 1e3, R_d / 1e3, -R_d / 1e3, R_d / 1e3) if full else qext
        keep = np.ones(len(c), bool) if full else (c[:, 0] > -2) & (c[:, 1] > -2)
        from scipy.interpolate import LinearNDInterpolator
        X, Y = np.meshgrid(np.linspace(ext[0], ext[1], 700), np.linspace(ext[2], ext[3], 700))
        log = isinstance(norm, LogNorm)
        v = np.log10(values[keep]) if log else values[keep]
        img = LinearNDInterpolator(c[keep], v)(X, Y)
        img = 10.0**img if log else img
        mask = np.hypot(X, Y) > R_d / 1e3
        img = np.ma.array(img, mask=mask | ~np.isfinite(img))
        im = ax.imshow(img, extent=ext, origin="lower", cmap=cmap, norm=norm)
        ax.set_aspect("equal")
        ax.axis("off")
        if full:
            ax.add_patch(plt.Circle((0, 0), R_d / 1e3, fill=False, lw=1))
        else:
            theta = np.linspace(0, np.pi / 2, 100)
            ax.plot(R_d / 1e3 * np.cos(theta), R_d / 1e3 * np.sin(theta), "k-", lw=1)
            ax.plot([0, 0, R_d / 1e3], [R_d / 1e3, 0, 0], "w-", lw=0)
        return im

    names = {1: "SFD (1 neighbour)", 2: "2 neighbours", 3: "MFD (3 neighbours)"}
    fig = plt.figure(figsize=(14, 19))
    grid = fig.add_gridspec(4, 4, width_ratios=[1, 1, 1, 0.06], hspace=0.12, wspace=0.05)
    hnorm = plt.Normalize(0, hmax)
    # row a: initial DEM, final relief SFD and MFD
    ax = fig.add_subplot(grid[0, 0])
    im = field_image(ax, evolution[1]["c"], evolution[1]["h0"], terrain, hnorm, full=True)
    ax.set_title("a   initial DEM", loc="left", fontsize=12)
    for col, N in ((1, 1), (2, 3)):
        ax = fig.add_subplot(grid[0, col])
        field_image(ax, evolution[N]["c"], evolution[N]["h"], terrain, hnorm)
        ax.set_title(f"{names[N]}, 100 kyr", fontsize=10)
    fig.colorbar(im, cax=fig.add_subplot(grid[0, 3]), label="elevation (m)")
    # rows b: flow accumulation at 20 and 50 kyr
    qnorm = LogNorm(3.0e6, 3.0e9)
    for row, snap in ((1, 20000), (2, 50000)):
        for col, N in enumerate(NEIGHBOURS):
            ax = fig.add_subplot(grid[row, col])
            im = field_image(ax, evolution[N]["c"], np.maximum(evolution[N]["frames"][snap], 1.0), flow_map, qnorm)
            ax.set_title(("b   " if (row, col) == (1, 0) else "") + f"{names[N]}, {snap // 1000} kyr",
                         loc="left" if (row, col) == (1, 0) else "center", fontsize=10)
        fig.colorbar(im, cax=fig.add_subplot(grid[row, 3]), label="flow accumulation PA (m³/yr)")
    # row c: cumulative erosion
    enorm = plt.Normalize(0, max(np.max(e["h0"] - e["h"]) for e in evolution.values()))
    for col, N in enumerate(NEIGHBOURS):
        ax = fig.add_subplot(grid[3, col])
        im = field_image(ax, evolution[N]["c"], evolution[N]["h0"] - evolution[N]["h"], erosion_map, enorm)
        ax.set_title(("c   " if col == 0 else "") + f"{names[N]}, erosion after 100 kyr",
                     loc="left" if col == 0 else "center", fontsize=10)
    fig.colorbar(im, cax=fig.add_subplot(grid[3, 3]), label="erosion (m)")
    fig.savefig(f"{out}/B1.2_landscape_neighbours.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
