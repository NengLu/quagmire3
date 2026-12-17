"""Figures and timings for docs/Flow_solver_KSP_vs_cascade.md.

Run from docs/figures/ (serial):  python make_flow_solver_figures.py
Writes flow_algorithms.png, flow_sparsity.png, flow_convergence.png, rebuild_breakdown.png
and prints the tables quoted in the document.
"""
import os
import sys
import time
import cProfile
import pstats

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "examples", "Benchmarks"))
from benchmark_utils import disc_points, make_surface   # noqa: E402
from petsc4py import PETSc                               # noqa: E402

rough_cone = lambda x, y: 1.0 - np.hypot(x, y) + 0.02 * np.sin(9 * x) * np.cos(7 * y)

# ---------------------------------------------------------------- 1. algorithm schematic
# a small river tree: node -> receiver; numbering is "mesh order" (not flow order)
recv = {0: 0, 1: 0, 2: 1, 3: 1, 4: 2, 5: 2, 6: 3, 7: 4, 8: 4, 9: 6}
pos = {0: (0, 0), 1: (0, 1), 2: (-1, 2), 3: (1, 2), 4: (-1.5, 3), 5: (-0.5, 3), 6: (1, 3),
       7: (-2, 4), 8: (-1, 4), 9: (1, 4)}
n = len(recv)
D = np.zeros((n, n))
for i, r in recv.items():
    if r != i:
        D[r, i] = 1.0                      # flux of i goes to r
v = np.ones(n)
cascade = [v.copy()]
term = v.copy()
while term.any():
    term = D @ term
    cascade.append(cascade[-1] + term)

fig, axes = plt.subplots(1, 5, figsize=(19, 4.6))
for k, ax in zip((0, 1, 3, len(cascade) - 1), axes[:4]):
    a = cascade[min(k, len(cascade) - 1)]
    for i, r in recv.items():
        if r != i:
            ax.add_patch(FancyArrowPatch(pos[i], pos[r], arrowstyle="-|>", mutation_scale=12, color="0.5", lw=1))
    sc = ax.scatter(*np.array([pos[i] for i in range(n)]).T, c=a, s=520, cmap="Blues", vmin=0, vmax=n,
                    edgecolors="k", zorder=3)
    for i in range(n):
        ax.text(*pos[i], f"{a[i]:.0f}", ha="center", va="center", fontsize=9, zorder=4,
                color="w" if a[i] > n / 2 else "k")
    ax.set_title(f"cascade iterate {k}:  a = Σ_(j≤{k}) Dʲ v" + ("  (converged)" if k == len(cascade) - 1 else ""),
                 fontsize=10)
    ax.set_xlim(-2.6, 1.8)
    ax.set_ylim(-0.6, 4.6)
    ax.axis("off")
ax = axes[4]
# block-Jacobi picture: two "ranks" own the subtrees, each solves its block exactly (ILU/LU of a tree)
own = np.array([0, 0, 1, 0, 1, 1, 0, 1, 1, 0])
for i, r in recv.items():
    if r != i:
        cross = own[i] != own[r]
        ax.add_patch(FancyArrowPatch(pos[i], pos[r], arrowstyle="-|>", mutation_scale=12,
                                     color="#d62728" if cross else "0.5", lw=2 if cross else 1))
ax.scatter(*np.array([pos[i] for i in range(n)]).T, c=["#a6cee3" if o == 0 else "#fdbf6f" for o in own], s=520,
           edgecolors="k", zorder=3)
for i in range(n):
    ax.text(*pos[i], str(i), ha="center", va="center", fontsize=9, zorder=4)
ax.set_title("KSP: block-Jacobi blocks (2 ranks)\nred = edges cut by the partition", fontsize=10)
ax.set_xlim(-2.6, 1.8)
ax.set_ylim(-0.6, 4.6)
ax.axis("off")
fig.suptitle(f"Cascade: one hop per iteration — this tree needs {len(cascade) - 1} mat-vecs (its longest path). "
             "Preconditioned solve: each block solved at once; iterations ≈ number of red crossings on a path + 1",
             fontsize=10, y=1.06)
fig.savefig(os.path.join(HERE, "flow_algorithms.png"), dpi=130, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 2. sparsity: mesh order vs stack order
x, y = disc_points(1.0, 0.1, jitter=0.5)
sp = make_surface(x, y, np.hypot(x, y) > 1 - 1e-9, rough_cone, downhill_neighbours=1, neighbour_rule="slope")
nn = sp.npoints
rec = np.asarray(sp.down_neighbour[1])
Dm = np.zeros((nn, nn))
for i in range(nn):
    if rec[i] != i:
        Dm[rec[i], i] = 1.0
A = np.eye(nn) - Dm
h = sp._graph_values(sp.topography)
stack = np.argsort(-h)                       # upstream first: a topological order (Braun & Willett stack)
P = A[np.ix_(stack, stack)]
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].spy(A, markersize=2)
axes[0].set_title(f"I − D in mesh order ({nn} nodes)\nILU(0) is not exact", fontsize=10)
axes[1].spy(P, markersize=2)
axes[1].set_title("I − D in stack (upstream-first) order\nlower triangular: one forward substitution", fontsize=10)
fig.savefig(os.path.join(HERE, "flow_sparsity.png"), dpi=130, bbox_inches="tight")
plt.close(fig)
print("lower-triangular in stack order:", np.allclose(np.triu(P, 1), 0))

# ---------------------------------------------------------------- 3. convergence histories (126k nodes)
x, y = disc_points(1.0, 0.005, jitter=0.5)
histories, conv_rows = {}, []
for N in (1, 3):
    sp = make_surface(x, y, np.hypot(x, y) > 1 - 1e-9, rough_cone, downhill_neighbours=N, neighbour_rule="slope")
    op = sp._flow_operator(False)
    b = sp.gvec.duplicate()
    sp.lvec.setArray(np.asarray(sp.area))
    sp.dm.localToGlobal(sp.lvec, b)
    for label, ksp_type, pc in (("Richardson, no PC (= cascade)", "richardson", "none"),
                                ("Richardson, Jacobi", "richardson", "jacobi"),
                                ("Richardson, block-Jacobi ILU(0) (former quagmire3 default)", "richardson", "bjacobi"),
                                ("Richardson, topological block solve (quagmire3 default)", "richardson", "topological"),
                                ("GMRES(30), no PC", "gmres", "none"),
                                ("GMRES, block-Jacobi ILU(0)", "gmres", "bjacobi"),
                                ("preonly, LU", "preonly", "lu")):
        ksp = PETSc.KSP().create()
        ksp.setOperators(op)
        ksp.setType(ksp_type)
        if pc == "topological":                  # exact block solve in flow order (quagmire3.flow)
            from quagmire3.flow import TopologicalBlockPC
            ksp.getPC().setType(PETSc.PC.Type.PYTHON)
            ksp.getPC().setPythonContext(TopologicalBlockPC(sp))
        else:
            ksp.getPC().setType(pc)
        ksp.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED if ksp_type != "preonly" else PETSc.KSP.NormType.NONE)
        ksp.setTolerances(rtol=1e-12, atol=0.0, max_it=600)
        res = []
        ksp.setMonitor(lambda k, its, rn: res.append(rn))
        xsol = b.duplicate()
        t = time.perf_counter()
        ksp.solve(b, xsol)
        wall = time.perf_counter() - t
        its = ksp.getIterationNumber()
        histories[(N, label)] = np.array(res) / b.norm() if res else np.array([1.0, 1e-16])
        conv_rows.append((N, label, its, ksp.getConvergedReason(), f"{1e3 * wall:.1f}"))
        ksp.destroy()
print("\nconvergence (126k nodes): N, solver, iterations, reason, ms")
for r in conv_rows:
    print("  ", r)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, N in zip(axes, (1, 3)):
    for (n_, label), r in histories.items():
        if n_ == N and len(r) > 1:
            ax.semilogy(np.arange(len(r)), np.maximum(r, 1e-17), label=label)
    ax.set_xlabel("iteration")
    ax.set_ylabel("||v − (I − D) a|| / ||v||")
    ax.set_title(f"Convergence, {x.size // 1000}k-node rough cone, {N} receiver{'s' if N > 1 else ''}\n"
                 "(Richardson without PC and with Jacobi coincide: D has a zero diagonal)", fontsize=10)
    ax.set_ylim(1e-17, 10)
    ax.legend(fontsize=7)
fig.savefig(os.path.join(HERE, "flow_convergence.png"), dpi=130, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 4. rebuild breakdown, quagmire3 vs fastscapelib vs Landlab
def profile_rebuild(N, dx, repeats=3):
    x, y = disc_points(1.0, dx, jitter=0.5)
    sp = make_surface(x, y, np.hypot(x, y) > 1 - 1e-9, rough_cone, downhill_neighbours=N, neighbour_rule="slope")
    h = sp._graph_values(sp.topography)
    for k in range(2):
        sp._set_height(h * (1 + 1e-7 * k))
    pr = cProfile.Profile()
    pr.enable()
    for k in range(repeats):
        sp._set_height(h * (1 + 1e-7 * (k + 2)))
        sp.upstream_area, sp.slope           # filled on access: include them, as a model reading them would
    pr.disable()
    st = pstats.Stats(pr).stats
    cum = {}
    for (fname, line, func), (cc, nc, tt, ct, callers) in st.items():
        cum[func] = cum.get(func, 0.0) + ct
    g = lambda f: cum.get(f, 0.0) / repeats
    stages = {
        "write MeshVariables (graph → uw3 P1 vectors)": g("_write_variable"),
        "receivers (argmax passes)": g("_build_down_neighbour_arrays"),
        "weights + CSR assembly of D^T, I − D^T, transpose": g("_build_downhill_matrix") - g("_build_down_neighbour_arrays"),
        "accumulate area (levels + topological block solve)": g("cumulative_flow"),
        "nodal slope": g("nodal_gradient"),
    }
    total = g("_set_height") + g("upstream_area") + g("slope")
    stages["other (sync, graph values, low points, ...)"] = total - sum(stages.values())
    return sp.npoints, total, stages, sp


rebuild = {}
for N in (1, 3):
    for dx in (0.01, 0.005):
        rebuild[(N, dx)] = profile_rebuild(N, dx)[:3]
print("\nrebuild breakdown (ms)")
for (N, dx), (npts, total, stages) in rebuild.items():
    print(f"  N={N} nodes={npts}: total {1e3 * total:.1f}")
    for k, v in stages.items():
        print(f"     {k:52s} {1e3 * v:8.1f}  ({100 * v / total:4.1f} %)")

# references on the same number of nodes
import fastscapelib as fs
npts, _, _, sp = profile_rebuild(1, 0.005, repeats=1)
status = np.where(np.asarray(sp.bmask), int(fs.NodeStatus.CORE.value), int(fs.NodeStatus.FIXED_VALUE.value)).astype(np.uint8)
tri = fs.TriMesh(np.ascontiguousarray(np.asarray(sp.coords)), np.ascontiguousarray(np.asarray(sp.simplices), dtype=np.uint64),
                 status)
h = sp._graph_values(sp.topography)
ref = {}
for label, ops in (("fastscapelib TriMesh, single flow", [fs.SingleFlowRouter()]),
                   ("fastscapelib TriMesh, single flow + MST sinks", [fs.SingleFlowRouter(), fs.MSTSinkResolver()]),
                   ("fastscapelib TriMesh, multiple flow (S^1)", [fs.MultiFlowRouter(1.0)])):
    graph = fs.FlowGraph(tri, ops)
    ts = []
    for _ in range(3):
        t = time.perf_counter()
        graph.update_routes(h)
        graph.accumulate(1.0)
        ts.append(time.perf_counter() - t)
    ref[label] = float(np.median(ts))
side = int(round(np.sqrt(npts)))
from landlab import RasterModelGrid
from landlab.components import FlowAccumulator
for label, director in (("Landlab raster, D8", "D8"), ("Landlab raster, MFD", "MFD")):
    grid = RasterModelGrid((side, side), xy_spacing=1.0)
    grid.add_field("topographic__elevation",
                   np.random.default_rng(1).random(grid.number_of_nodes) + grid.x_of_node * 1e-3, at="node")
    fa = FlowAccumulator(grid, flow_director=director)
    ts = []
    for _ in range(3):
        t = time.perf_counter()
        fa.run_one_step()
        ts.append(time.perf_counter() - t)
    ref[label + f" ({side}×{side})"] = float(np.median(ts))
print("\nreference codes, route + accumulate (ms):")
for k, v in ref.items():
    print(f"  {k:52s} {1e3 * v:8.1f}")

fig, ax = plt.subplots(figsize=(11, 5))
colors = plt.cm.tab10(np.arange(8))
labels = []
ypos = 0
for (N, dx), (npts_, total, stages) in rebuild.items():
    if dx != 0.005:
        continue
    left = 0.0
    for c, (k, v) in zip(colors, stages.items()):
        ax.barh(ypos, 1e3 * v, left=left, color=c, label=k if ypos == 0 else None)
        left += 1e3 * v
    labels.append(f"quagmire3 rebuild, N = {N}")
    ypos += 1
for k, v in ref.items():
    ax.barh(ypos, 1e3 * v, color="0.4")
    ax.text(1e3 * v, ypos, f" {1e3 * v:.0f} ms", va="center", fontsize=8)
    labels.append(k)
    ypos += 1
ax.set_yticks(range(len(labels)), labels, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel(f"wall time per height change (ms), ~{npts // 1000}k nodes, serial")
ax.set_title("What one network rebuild costs")
ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
fig.savefig(os.path.join(HERE, "rebuild_breakdown.png"), dpi=130, bbox_inches="tight")
plt.close(fig)
