"""Figure for docs/quagmire3_summary.md: lowest-neighbour (Quagmire) vs steepest-neighbour receivers.

Run from docs/figures/:  python make_receiver_figure.py   (writes receiver_rules.png)
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "examples", "Benchmarks"))
from benchmark_utils import hex_points, disc_points, make_surface   # noqa: E402

RULES = (("height", "#d95f02", "lowest neighbour (Quagmire)"), ("slope", "#7570b3", "steepest neighbour (quagmire3 default)"))


def surfaces(x, y, outflow, h):
    return {rule: make_surface(x, y, outflow, h, downhill_neighbours=1, neighbour_rule=rule) for rule, _, _ in RULES}


def trace(sp, start, steps=10000):
    """Follow down_neighbour[1] from node ``start`` to the first outflow node (water leaves there)."""
    path, node = [start], start
    interior = np.asarray(sp.bmask)
    for _ in range(steps):
        nxt = int(sp.down_neighbour[1][node])
        if nxt == node or not interior[node] and len(path) > 1:
            break
        path.append(nxt)
        node = nxt
    return np.asarray(sp.coords)[path]


def angles(sp, grad):
    """Angle (deg) between each node's receiver edge and the steepest-descent direction -grad h."""
    c = np.asarray(sp.coords)
    nodes = np.arange(sp.npoints)
    down = sp.down_neighbour[1]
    keep = (down != nodes) & np.asarray(sp.bmask)
    e = c[down[keep]] - c[keep]
    g = -grad(c[keep])
    cos = np.sum(e * g, axis=1) / (np.linalg.norm(e, axis=1) * np.linalg.norm(g, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1))), keep


fig = plt.figure(figsize=(17, 10.5))
grid = fig.add_gridspec(2, 3, hspace=0.28, wspace=0.25)

# (a) receivers on a jittered cone h = 1 - r (exact flow: radially outward)
xa, ya = disc_points(1.0, 0.05, jitter=0.5)
cone_a = surfaces(xa, ya, np.hypot(xa, ya) > 1 - 1e-9, lambda x, y: 1.0 - np.hypot(x, y))
ax = fig.add_subplot(grid[0, 0])
ca = np.asarray(cone_a["height"].coords)
ax.triplot(ca[:, 0], ca[:, 1], cone_a["height"].simplices, color="0.85", lw=0.6)
window = (ca[:, 0] > 0.32) & (ca[:, 0] < 0.68) & (ca[:, 1] > -0.18) & (ca[:, 1] < 0.18)
offset = {"height": 0.003, "slope": -0.003}
for rule, colour, label in RULES:
    s = cone_a[rule]
    d = s.down_neighbour[1]
    sel = window & (d != np.arange(s.npoints))
    differs = sel & (cone_a["height"].down_neighbour[1] != cone_a["slope"].down_neighbour[1])
    ax.quiver(ca[sel, 0], ca[sel, 1] + offset[rule], ca[d[sel], 0] - ca[sel, 0], ca[d[sel], 1] - ca[sel, 1],
              color=colour, angles="xy", scale_units="xy", scale=1.0, width=0.007, alpha=0.9,
              label=f"{label} ({differs.sum()} of {sel.sum()} differ)" if rule == "height" else label)
r = ca[window] / np.linalg.norm(ca[window], axis=1)[:, None]
ax.quiver(ca[window, 0], ca[window, 1], r[:, 0], r[:, 1], color="k", angles="xy", scale_units="xy",
          scale=40.0, width=0.004, label="exact direction (radial)")
ax.set_xlim(0.35, 0.65)
ax.set_ylim(-0.15, 0.15)
ax.set_aspect("equal")
ax.set_title("(a) Receiver of each node, cone h = 1 − r, jittered mesh", fontsize=10)
ax.legend(fontsize=7.5, loc="upper left")

# (b) flow paths traced from the right edge of a jittered plane h = 0.1 x
stats = {}
dx = 0.05
x, y = hex_points(1.0, 1.0, dx, jitter=0.5)
plane = surfaces(x, y, x < 1e-9, lambda x, y: 0.1 * x)
c = np.asarray(plane["height"].coords)
ax = fig.add_subplot(grid[0, 1])
starts = np.where((c[:, 0] > 1 - 1e-9) & (c[:, 1] > 0.04) & (c[:, 1] < 0.96))[0][::2]
for rule, colour, label in RULES:
    s = plane[rule]
    dev = []
    for k, n in enumerate(starts):
        p = trace(s, n)
        ax.plot(p[:, 0], p[:, 1], "-", color=colour, lw=1.2, alpha=0.9, label=label if k == 0 else None)
        dev.append(np.max(np.abs(p[:, 1] - p[0, 1])))
    lengths = [np.sum(np.linalg.norm(np.diff(trace(s, n), axis=0), axis=1)) / (c[n, 0] - trace(s, n)[-1, 0])
               for n in starts]
    stats[rule] = (np.mean(lengths), np.mean(dev) / dx)
for n in starts:
    ax.axhline(c[n, 1], color="k", lw=0.3, ls=":")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_aspect("equal")
ax.set_title("(b) Flow paths on a jittered plane h = 0.1 x (dotted: exact)", fontsize=10)
ax.set_xlabel("path length / straight: lowest {:.3f}, steepest {:.3f};  mean sideways drift: {:.2f} / {:.2f} cells"
              .format(stats["height"][0], stats["slope"][0], stats["height"][1], stats["slope"][1]), fontsize=8.5)
ax.legend(fontsize=8, loc="lower right")

# (c) angle between receiver edge and steepest descent
ax = fig.add_subplot(grid[0, 2])
xd, yd = disc_points(1.0, 0.02, jitter=0.5)
cone = surfaces(xd, yd, np.hypot(xd, yd) > 1 - 1e-9, lambda x, y: 1.0 - np.hypot(x, y))
grad_cone = lambda c: -c / np.maximum(np.linalg.norm(c, axis=1), 1e-12)[:, None]
bins = np.linspace(0, 60, 61)
for rule, colour, label in RULES:
    phi, _ = angles(cone[rule], grad_cone)
    phi = phi[np.isfinite(phi)]
    ax.hist(phi, bins=bins, histtype="stepfilled", alpha=0.45, color=colour, density=True,
            label=f"{label}: mean {np.nanmean(phi):.1f}°,\n  mean cos φ − 1 = {np.nanmean(np.cos(np.radians(phi))) - 1:+.1%}")
ax.set_xlabel("angle between receiver edge and −∇h (degrees)")
ax.set_ylabel("density")
ax.set_title("(c) Direction error of the receiver (cone, jittered, dx = 0.02)", fontsize=10)
ax.legend(fontsize=7.5)

# (d), (e) concentric rings: the lowest-neighbour rule spirals
xr, yr = disc_points(1.0, 0.04, jitter=0.0)
rings = surfaces(xr, yr, np.hypot(xr, yr) > 1 - 1e-9, lambda x, y: 1.0 - np.hypot(x, y))
cr = np.asarray(rings["height"].coords)
r_nodes = np.hypot(cr[:, 0], cr[:, 1])
starts = np.where((r_nodes > 0.1) & (r_nodes < 0.14))[0]
for col, (rule, colour, label) in enumerate(RULES):
    ax = fig.add_subplot(grid[1, col])
    s = rings[rule]
    ax.triplot(cr[:, 0], cr[:, 1], s.simplices, color="0.9", lw=0.4)
    turn, length = [], []
    for n in starts:
        p = trace(s, n)
        ax.plot(p[:, 0], p[:, 1], "-", color=colour, lw=1.0)
        t0, t1 = np.arctan2(p[0, 1], p[0, 0]), np.arctan2(p[-1, 1], p[-1, 0])
        turn.append(abs(np.degrees(np.angle(np.exp(1j * (t1 - t0))))))
        length.append(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)) / (np.linalg.norm(p[-1]) - np.linalg.norm(p[0])))
    for t in np.linspace(0, 2 * np.pi, 13)[:-1]:
        ax.plot([0, np.cos(t)], [0, np.sin(t)], "k:", lw=0.4)
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, lw=1.2))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"({'de'[col]}) {label}, ring mesh\nmean |turn| {np.mean(turn):.1f}°, "
                 f"length/radial {np.mean(length):.2f} (exact 0°, 1)", fontsize=10)

# (f) summary of the benchmark numbers
ax = fig.add_subplot(grid[1, 2])
metrics = [("B3 misclassified\narea, corrugated", 1.36, 0.43, "%"), ("B3 misclassified\narea, Voronoi", 0.52, 0.17, "%"),
           ("B1.2 misrouted /\nwedge area", 27.0, 17.0, "%"), ("B1.2 rings: area\nlost by rotation", 24.0, 5.0, "%"),
           ("B5a slope bias\n(cone)", 9.9, 4.3, "%"), ("B5c steady-state\nrelief excess", 12.0, 0.0, "%")]
yk = np.arange(len(metrics))
ax.barh(yk + 0.2, [m[1] for m in metrics], height=0.38, color=RULES[0][1], label=RULES[0][2])
ax.barh(yk - 0.2, [m[2] for m in metrics], height=0.38, color=RULES[1][1], label=RULES[1][2])
for k, m in enumerate(metrics):
    ax.text(m[1], k + 0.2, f" {m[1]:g}", va="center", fontsize=8)
    ax.text(m[2], k - 0.2, f" {m[2]:g}", va="center", fontsize=8)
ax.set_yticks(yk, [m[0] for m in metrics], fontsize=8)
ax.invert_yaxis()
ax.set_xscale("symlog", linthresh=1)
ax.set_xlabel("error (%), smaller is better")
ax.set_title("(f) Benchmark errors, lowest vs steepest receiver", fontsize=10)
ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)

# move (f) next to (e): the grid has (d), (e), (f) in row 2
fig.savefig(os.path.join(HERE, "receiver_rules.png"), dpi=140, bbox_inches="tight")
print("wrote receiver_rules.png")
