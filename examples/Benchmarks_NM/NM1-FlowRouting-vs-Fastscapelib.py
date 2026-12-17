# %% [markdown]
# # NM1: flow routing and accumulation — quagmire3 against fastscapelib on the same mesh
#
# fastscapelib (Bovy, Braun et al.) is the C++ library behind FastScape. Its
# `TriMesh` grid accepts an existing triangulation, so both codes can route
# water on **exactly the same triangles**:
#
# - **quagmire3:** `Quagmire(neighbour_rule="slope")`, PETSc KSP accumulation (or the cascade).
# - **fastscapelib:** `SingleFlowRouter` / `MultiFlowRouter(slope_exp)`, accumulation in topological order.
#
# **Checks.**
#
# 1. **Single flow direction (SFD).** The receivers should be identical node by
#    node, because both use steepest descent (drop / distance). So should the
#    upstream node counts.
# 2. **Accuracy against the analytic cone.** The contour flux of B1 (KS distance)
#    for:
#    - SFD in both codes;
#    - fastscapelib's multiple-flow router with $S^{1/2}$ and $S^1$ weights;
#    - quagmire3's MFD with 2 and 3 receivers.
#
#    The MFD schemes differ. fastscapelib sends water to *all* lower neighbours;
#    quagmire3 sends it to the $N$ steepest.
# 3. **Cost.** Wall time to route and accumulate, against mesh size.

# %%
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nm_utils import (fs, disc_points, make_surface, fs_trimesh_like, Timer, print_table, FIG_DIR, gather)
from benchmark_utils import cumulative_flux_distance

surfaces = {
    "cone": lambda x, y: 1.0 - np.hypot(x, y),
    "rough cone": lambda x, y: 1.0 - np.hypot(x, y) + 0.05 * np.sin(7 * x) * np.cos(5 * y),
    "sombrero": lambda x, y: (np.exp(-0.025 * (5 * np.hypot(x, y)) ** 4)
                              + 0.25 * np.hypot(x, y) ** 4 * np.cos(5.0 * np.arctan2(y, x) + 0.5) ** 2
                              + 0.5 * (1.0 - np.hypot(x, y))),
}

# %% [markdown]
# ## 1. SFD: node-by-node identity

# %%
rows = []
for name, h in surfaces.items():
    x, y = disc_points(1.0, 0.02, jitter=0.5)
    sp = make_surface(x, y, np.hypot(x, y) > 1 - 1e-9, h, downhill_neighbours=1, neighbour_rule="slope")
    mesh = fs_trimesh_like(sp)
    graph = fs.FlowGraph(mesh, [fs.SingleFlowRouter()])
    elev = sp._graph_values(sp.topography)
    graph.update_routes(elev)
    interior = np.asarray(sp.bmask)
    same_receiver = np.mean((graph.impl().receivers[:, 0] == np.asarray(sp.down_neighbour[1]))[interior])
    count_fs = graph.accumulate(1.0 / mesh.nodes_areas())
    count_uw = sp.cumulative_flow(np.ones(sp.npoints))
    area_fs = graph.accumulate(1.0)
    area_uw = sp._graph_values(sp.upstream_area)
    rows.append((name, sp.npoints, f"{same_receiver:.4f}",
                 f"{np.max(np.abs(count_fs - count_uw)[interior]):.0f}",
                 f"{np.median(np.abs(area_fs / area_uw - 1)[interior]):.1e}",
                 f"{np.max(np.abs(area_fs / area_uw - 1)[interior]):.1e}"))
print_table(("surface", "nodes", "same receiver (interior)", "max |count diff|",
             "median |A_fs/A_uw - 1|", "max |A_fs/A_uw - 1|"), rows)

# %% [markdown]
# **Receivers.** Identical at every interior node of the cone and the rough cone.
# On the sombrero a handful of near-ties on flat ground go the other way (a
# count difference of at most 3 nodes).
#
# **Drainage areas.** They differ only because the two codes define a node's own
# area differently: in the median by under 1 %, and by up to 60 % at nodes that
# drain only themselves.
#
# - fastscapelib uses a cell area for each node;
# - quagmire3 uses one third of the area of every triangle at the node (barycentric, Quagmire's `ntriw`).
#
# Both total the domain area. Boundary nodes differ by design: in fastscapelib a
# fixed-value node ends the flow, while in quagmire3 (as in Quagmire) outflow nodes
# keep routing along the boundary to a sink.

# %% [markdown]
# ## 2. Accuracy against the analytic cone (contour flux, B1)

# %%
def fs_contour_flux(graph, coords, area, distance, position, level, bins):
    """Flux A_i w_ij across the contour distance == level, for a fastscapelib flow graph."""
    impl = graph.impl()
    d = distance(coords)
    flux = np.zeros(len(bins) - 1)
    for k in range(impl.receivers.shape[1]):
        i = np.arange(len(d))
        j = impl.receivers[:, k]
        valid = (k < impl.receivers_count) & (j != i)
        i, j = i[valid], j[valid]
        cross = (d[i] > level) & (d[j] <= level)
        i, j = i[cross], j[cross]
        t = (d[i] - level) / (d[i] - d[j])
        where = position(coords[i] + t[:, None] * (coords[j] - coords[i]))
        flux += np.histogram(where, bins=bins, weights=area[i] * impl.receivers_weight[i, k])[0]
    return flux


from benchmark_utils import contour_flux

rho = 0.6
bins = np.linspace(-np.pi, np.pi, 401)
exact = 0.5 * rho**2 * np.diff(bins)
theta = lambda c: np.arctan2(c[:, 1], c[:, 0])
dist = lambda c: -np.hypot(c[:, 0], c[:, 1])
acc_rows, sizes = [], (0.05, 0.025, 0.0125)
ks = {}
for dx in sizes:
    x, y = disc_points(1.0, dx, jitter=0.5)
    out = np.hypot(x, y) > 1 - 1e-9
    for label, N in (("quagmire3 SFD", 1), ("quagmire3 MFD, 2 receivers", 2), ("quagmire3 MFD, 3 receivers", 3)):
        sp = make_surface(x, y, out, surfaces["cone"], downhill_neighbours=N, neighbour_rule="slope")
        ks.setdefault(label, []).append(cumulative_flux_distance(contour_flux(sp, dist, theta, -rho, bins), exact))
    mesh = fs_trimesh_like(sp)
    elev = sp._graph_values(sp.topography)
    coords = np.asarray(sp.coords)
    for label, router in (("fastscapelib SFD", fs.SingleFlowRouter()),
                          ("fastscapelib MFD, S^0.5", fs.MultiFlowRouter(0.5)),
                          ("fastscapelib MFD, S^1", fs.MultiFlowRouter(1.0))):
        graph = fs.FlowGraph(mesh, [router])
        graph.update_routes(elev)
        area = graph.accumulate(1.0)
        ks.setdefault(label, []).append(cumulative_flux_distance(
            fs_contour_flux(graph, coords, area, dist, theta, -rho, bins), exact))
for label, e in ks.items():
    acc_rows.append((label, *(f"{v:.3f}" for v in e)))
print_table(("routing (cone, contour r = 0.6)", *(f"KS dx={d}" for d in sizes)), acc_rows)

# %% [markdown]
# **SFD.** The two codes give identical KS distances, because the routing is identical.
#
# **MFD.** fastscapelib routes to all lower neighbours and quagmire3 to the 2 or 3
# steepest. Both are much closer to the exact divergent flow than SFD.
#
# - At dx = 0.0125, quagmire3 with 3 receivers (0.010) and fastscapelib's all-neighbour
#   routing (0.012–0.013) are about equally good.
# - fastscapelib is better on coarse meshes, because it uses all the downhill
#   directions.

# %% [markdown]
# ## 3. Cost of routing + accumulation

# %%
cost_rows, cost = [], {}
for dx in (0.04, 0.02, 0.01, 0.005):
    x, y = disc_points(1.0, dx, jitter=0.5)
    sp = make_surface(x, y, np.hypot(x, y) > 1 - 1e-9, surfaces["rough cone"], downhill_neighbours=1,
                      neighbour_rule="slope")
    elev = sp._graph_values(sp.topography)
    t_rebuild, t_acc, t_fs = Timer(), Timer(), Timer()
    for _ in range(3):
        with t_rebuild:
            sp._set_height(elev)                      # rebuild the quagmire3 network (routing + matrices + area)
        with t_acc:
            sp.cumulative_flow(np.asarray(sp.area), warm_start=None)
    mesh = fs_trimesh_like(sp)
    graph = fs.FlowGraph(mesh, [fs.SingleFlowRouter()])
    for _ in range(3):
        with t_fs:
            graph.update_routes(elev)
            graph.accumulate(1.0)
    cost[dx] = (sp.npoints, t_rebuild.total / 3, t_acc.total / 3, t_fs.total / 3)
    cost_rows.append((sp.npoints, f"{1e3 * t_rebuild.total / 3:.1f}", f"{1e3 * t_acc.total / 3:.2f}",
                      f"{1e3 * t_fs.total / 3:.2f}"))
print_table(("nodes", "quagmire3 rebuild (ms)", "quagmire3 accumulate, KSP (ms)", "fastscapelib route + accumulate (ms)"),
            cost_rows)

# %% [markdown]
# **Accumulation.** quagmire3's PETSc solve of $(\mathbf I - \mathbf D)\mathbf a = \mathbf v$
# (B6) takes about as long as fastscapelib's routing plus its single O(n)
# traversal in compiled code, and less on large meshes.
#
# **Rebuild.** Rebuilding the network after a height change (receivers, matrices,
# drainage area) costs 2–3× the accumulation: 42 ms at 126k nodes, against
# fastscapelib's 23 ms for route + accumulate. Until 2026-11-29 it was 426 ms,
# 30× the accumulation (neighbour sorting by lexsort, per-receiver matrix
# assembly, writes into underworld3 variables, the slope); see
# docs/Flow_solver_KSP_vs_cascade.md §3 and examples/Benchmarks/B7.
#
# **What quagmire3 buys with that cost.**
#
# - MPI-distributed meshes;
# - underworld3 fields and solvers;
# - coupling to uw3 tectonics.
#
# fastscapelib runs on one process.

# %% [markdown]
# ## Figure

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
ax = axes[0]
for label, e in ks.items():
    ax.loglog(sizes, e, "o-" if label.startswith("quagmire3") else "s--", label=label)
ax.set_xlabel("mesh size dx")
ax.set_ylabel("KS distance of the contour flux (cone)")
ax.set_title("NM1. Routing accuracy, same triangles in both codes")
ax.legend(fontsize=7)
ax = axes[1]
n = [cost[d][0] for d in cost]
ax.loglog(n, [1e3 * cost[d][1] for d in cost], "o-", label="quagmire3 rebuild of the network")
ax.loglog(n, [1e3 * cost[d][2] for d in cost], "s-", label="quagmire3 accumulation (KSP)")
ax.loglog(n, [1e3 * cost[d][3] for d in cost], "^-", label="fastscapelib route + accumulate")
ax.set_xlabel("nodes")
ax.set_ylabel("wall time (ms)")
ax.set_title("NM1. Cost per call (serial)")
ax.legend(fontsize=8)
fig.savefig(f"{FIG_DIR}/NM1_routing.png", dpi=140, bbox_inches="tight")
plt.close(fig)
