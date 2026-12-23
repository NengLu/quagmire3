"""Figures for docs/Depressions_flats_breaching.md (run from this folder, serial).

depression_methods.png : one dammed, winding valley treated four ways (plan view and long profile)
flat_gradients.png     : the flat-gradient construction on an exactly flat floor
"""
import sys
sys.path.insert(0, "../../src")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
import matplotlib.tri as mtri
import underworld3 as uw

from quagmire3 import Quagmire
from quagmire3 import flow as qflow

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10})


# ------------------------------------------------------------------ figure 1: a dammed valley

def bed(x):
    return 0.5 + 0.15 * np.sin(4.0 * x)


def valley(X, lagoon=False):
    """A winding valley falling to the Left edge, dammed at x = 0.8 by a barrier whose crest is
    lowest at y = 0.12, away from the valley; optionally a lagoon just upstream of it."""
    x, y = X[:, 0], X[:, 1]
    h = 0.25 * x + 0.8 * (y - bed(x)) ** 2 - 0.06 * np.exp(-((y - bed(x)) / 0.05) ** 2)
    crest = 0.55 - 0.25 * np.exp(-((y - 0.12) / 0.08) ** 2)
    h = np.where(np.abs(x - 0.8) < 0.035, np.maximum(h, crest), h)
    pond = ((x - 1.05) / 0.15) ** 2 + ((y - bed(1.05)) / 0.12) ** 2 < 1.0
    return h, pond


def build(**kw):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0, 0), maxCoords=(2, 1), cellSize=0.03, regular=False)
    sp = Quagmire(mesh, downhill_neighbours=1, outflow_boundaries=["Left"], **kw)
    h, pond = valley(np.asarray(sp.topography.coords))
    sp.set_topography(h)
    return sp, pond


def network(sp, ax, threshold=0.01):
    area = sp.cumulative_flow(sp.area)
    r = sp.down_neighbour[1]
    k = np.flatnonzero((area > threshold) & (r != np.arange(sp.npoints)))
    seg = np.stack([sp.coords[k], sp.coords[r[k]]], axis=1)
    ax.add_collection(LineCollection(seg, linewidths=0.4 + 3.0 * np.sqrt(area[k] / area.max()),
                                     colors="#1f4e9c", zorder=3))
    return area


def plan(sp, ax, title, height=None):
    h = sp._height if height is None else height
    ax.tricontourf(sp.coords[:, 0], sp.coords[:, 1], h, levels=np.linspace(-0.1, 0.8, 19), cmap="YlOrBr",
                   extend="both")
    network(sp, ax)
    xs = np.linspace(0, 2, 300)
    ax.plot(xs, bed(xs), "r--", lw=0.8, zorder=4)
    ax.plot([0.8, 0.8], [0, 1], color="k", lw=0.5, ls=":", zorder=2)
    ax.plot(0.8, 0.12, "kv", ms=5, zorder=5)
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 1)
    ax.set_aspect(1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, loc="left", fontsize=9)


def along_bed(sp, values, xs):
    tree = cKDTree(sp.coords)
    _, k = tree.query(np.column_stack([xs, bed(xs)]))
    return values[k]


base, pond = build()
h0 = base._height.copy()

fill, _ = build()
for _ in range(40):
    if len(fill.identify_low_points()) == 0:
        break
    fill.low_points_swamp_fill()

lc, _ = build(depression_routing="least_cost")
br, _ = build(depression_routing="least_cost")
report = br.breach_depressions(max_depth=0.6, max_length=0.3)
lag, pond = build(depression_routing="least_cost")
lag.set_outflow_mask(pond.astype(float))

fig = plt.figure(figsize=(15, 5.4), constrained_layout=True)
grid = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.95])
cases = [
    (fill, "(a) swamp fill", fill._height,
     "raise the depression to a cone about\nits spill point: straight lines to it"),
    (lc, "(b) least-cost routing", h0,
     "priority flood from the outlets: each node\ndrains to the node it was reached from"),
    (br, "(c) breaching", br._height,
     "cut the cheapest path through the rim\n(height above the pit x length)"),
    (lag, "(d) outflow mask", h0,
     "the lagoon is a sink: rivers end at\nits shore, nothing to fill behind it"),
]
xs = np.linspace(0.0, 2.0, 400)
for col, (sp, title, h, note) in enumerate(cases):
    ax = fig.add_subplot(grid[0, col])
    plan(sp, ax, title + "\n" + note, h)
    if sp is lag:
        th = np.linspace(0, 2 * np.pi, 100)
        ax.fill(1.05 + 0.15 * np.cos(th), bed(1.05) + 0.12 * np.sin(th), color="#7fc8f8", zorder=2.5)
    if sp is br:
        cut = sp._height < h0 - 0.05
        ax.plot(sp.coords[cut, 0], sp.coords[cut, 1], "o", ms=2.5, mfc="none", mec="m", zorder=5)

    ax = fig.add_subplot(grid[1, col])
    ax.plot(xs, along_bed(base, h0, xs), color="0.3", lw=1.2, label="ground along the bed")
    if sp is fill:
        ax.plot(xs, along_bed(sp, sp._height, xs), color="C1", lw=1.5, label="filled surface")
    elif sp is br:
        ax.plot(xs, along_bed(sp, sp._height, xs), color="m", lw=1.5, label="breached surface")
        ax.plot(xs, along_bed(sp, sp.water_level, xs), color="C0", lw=1, ls="--", label="water level left")
    else:
        ax.plot(xs, along_bed(sp, sp.water_level, xs), color="C0", lw=1.5, label="water level (not a new surface)")
    ax.axvline(0.8, color="k", lw=0.5, ls=":")
    ax.set_xlim(0, 2)
    ax.set_ylim(-0.1, 0.6)
    ax.set_xlabel("x along the valley (outlet at left)")
    if col == 0:
        ax.set_ylabel("height")
    ax.legend(loc="upper left", fontsize=7, frameon=False)

fig.suptitle("Treating a dammed valley. Red dashed: the creek bed; dotted: the barrier, ▼ its lowest crest point; "
             "blue: the river network (width ~ upstream area)", fontsize=10)
fig.savefig("depression_methods.png", dpi=150)
print("depression_methods.png", report)


# ------------------------------------------------------------------ figure 2: flat gradients

def floor(flat_routing):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0, 0), maxCoords=(2, 1), cellSize=0.04, regular=False)
    sp = Quagmire(mesh, downhill_neighbours=1, outflow_boundaries=["Left"], depression_routing="least_cost",
                  flat_routing=flat_routing)
    X = np.asarray(sp.topography.coords)
    x, y = X[:, 0], X[:, 1]
    h = 1.0 + 2 * np.maximum(np.maximum(np.maximum(0.2 - y, y - 0.8), np.maximum(x - 1.7, 0)), 0)
    gap = (x < 0.3) & (np.abs(y - 0.5) < 0.05)
    sp.set_topography(np.where(x < 0.3, np.where(gap, 1.0 - 0.5 * (0.3 - x), 1.0 + 2 * (0.3 - x)), h))
    return sp


plain = floor(None)
grad = floor("gradients")

# the construction, recomputed here as in quagmire3.flow._ponded_routes
table, coords, (h, seed) = grad._gathered_graph(grad._height, grad._outflow_seeds().astype(float))
seed = seed > 0.5
level, parent = qflow._priority_flood(h, seed, table, qflow._position_key(coords))
n = h.size
valid = table >= 0
safe = np.where(valid, table, 0)
lower = (np.where(valid, level[safe], np.inf) < level[:, None]).any(axis=1)
ponded = ~seed & ((level > h) | ~lower) & (parent != np.arange(n))
i, j, length = qflow._edge_list(table, coords)
e = ponded[i] & ponded[j] & (h[i] == h[j])
g = csr_matrix((length[e], (i[e], j[e])), shape=(n, n))
_, label = connected_components(g, directed=False)
floor_label = np.bincount(label[ponded]).argmax()
ponded = ponded & (label == floor_label)                    # the floor (one flat patch)
outlet = ponded & ~ponded[parent]
higher = ponded & (valid & (np.where(valid, h[safe], -np.inf) > h[:, None])).any(axis=1)
towards = dijkstra(g, directed=False, indices=np.flatnonzero(outlet), min_only=True)
from_high = dijkstra(g, directed=False, indices=np.flatnonzero(higher), min_only=True)
fin = np.isfinite(from_high) & ponded
fin = fin & ponded
away = np.where(fin, from_high[fin].max() - from_high, np.nan)
towards = np.where(ponded & np.isfinite(towards), towards, np.nan)
value = 2 * towards + away

fig, axes = plt.subplots(2, 2, figsize=(12, 6.4), constrained_layout=True)


def flat_axes(ax, title):
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 1)
    ax.set_aspect(1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, loc="left")
    ax.plot([0.3, 1.7, 1.7, 0.3, 0.3], [0.2, 0.2, 0.8, 0.8, 0.2], color="k", lw=0.5, ls=":")


tri = mtri.Triangulation(coords[:, 0], coords[:, 1])


def field(ax, values, title, cmap, label):
    filled = np.where(np.isfinite(values), values, 0.0)
    t = mtri.Triangulation(coords[:, 0], coords[:, 1], tri.triangles,
                           mask=~np.isfinite(values)[tri.triangles].all(axis=1))
    c = ax.tricontourf(t, filled, levels=14, cmap=cmap)
    ax.plot(coords[outlet, 0], coords[outlet, 1], "s", ms=3, color="lime", label="outlet of the flat")
    ax.plot(coords[higher, 0], coords[higher, 1], ".", ms=2, color="k", label="next to higher ground")
    fig.colorbar(c, ax=ax, shrink=0.8, label=label)
    flat_axes(ax, title)


field(axes[0, 0], towards, "(a) towards: distance to the flat's outlet", "viridis", "distance")
axes[0, 0].legend(loc="upper right", fontsize=7)
field(axes[0, 1], away, "(b) away: largest distance from higher ground − distance from it", "magma", "distance")
field(axes[1, 0], value, "(c) 2 × towards + away, and the flow down it", "cividis", "value")
network(grad, axes[1, 0], threshold=0.004)
ax = axes[1, 1]
ax.tricontourf(plain.coords[:, 0], plain.coords[:, 1], plain._height, levels=[0.5, 0.999, 1.001, 2, 3],
               colors=["#fde8c8", "#f6f6f6", "#f3c78b", "#d98c3a"])
network(plain, ax, threshold=0.004)
flat_axes(ax, "(d) without flat gradients: the order the search reached the nodes")
fig.suptitle("Flat gradients on an exactly flat floor (dotted) with one outlet to the left "
             "(Garbrecht & Martz 1997; Barnes, Lehman & Mulla 2014)", fontsize=10)
fig.savefig("flat_gradients.png", dpi=150)
print("flat_gradients.png")
