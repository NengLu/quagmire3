# %% [markdown]
# # Benchmark 7: the cost of a network rebuild
#
# After every height change quagmire3 rebuilds the flow network: receivers, the
# downhill matrix, the drainage area, the slope. P1 made the drainage-area solve
# cheap, after which the rebuild itself dominated the run
# (docs/Flow_solver_KSP_vs_cascade.md, section 3). The changes of section 3.4:
#
# | Stage | Before | Now |
# |---|---|---|
# | write MeshVariables | `var.array[...] = ...` (a new sub-DM per write); every field after every change | straight into the PETSc local vector, cached sub-DM; `upstream_area` and `slope` written only when read |
# | receivers | neighbour distances recomputed; `lexsort` of every row | distances cached; N vectorised `argmax` passes |
# | downhill matrix | per receiver: assemble, copy, transpose, scale, MatAXPY | one CSR assembly of $\mathbf D^T$ and of $\mathbf I - \mathbf D^T$, one transpose; values in place when the receivers are unchanged |
# | drainage area | Richardson + block-Jacobi ILU(0) in mesh order | on one rank, Richardson + exact block solves in flow order (hybrid IDA, `flow_pc="topological"`); ILU(0) on several ranks (`flow_pc="auto"`) |
# | nodal slope | every rebuild | when a model or the user reads it |
#
# **This benchmark.**
#
# - **7a. Same network:** the receivers equal a full sort and the downhill matrix
#   equals the former per-receiver assembly (also tested in `tests/test_rebuild.py`).
# - **7b. Cost of one rebuild,** stage by stage (`sp.timings`), at 32k and 126k
#   nodes, 1 and 3 receivers; with and without reading `upstream_area` and `slope`.
# - **7c. KSP iterations** for the drainage area: ILU(0) against the topological
#   block solve, cold and warm.
#
# The figures quoted for the former code were measured on the same machine
# (the code of 2026-11-24). Run on 1 or several ranks.

# %%
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from petsc4py import PETSc
from mpi4py import MPI

import underworld3 as uw
import os, sys
sys.path.insert(0, os.path.join("..", "2_Benchmarks_Analytic"))   # benchmark_utils
from benchmark_utils import disc_points, make_surface, print_table, fig_dir

out = fig_dir()
NP = uw.mpi.size


def rough_cone(x, y):
    return 1.0 - np.hypot(x, y) + 0.02 * np.sin(9 * x) * np.cos(7 * y)


def terraced(x, y):
    return np.round(np.maximum(1.0 - np.hypot(x, y), 0.6), 2)


def surface(dx, N, height=rough_cone, rule="slope"):
    x, y = disc_points(1.0, dx, jitter=0.5)
    return make_surface(x, y, np.hypot(x, y) > 1 - 1e-9, height, downhill_neighbours=N, neighbour_rule=rule)


def gmax(value):
    return uw.mpi.comm.allreduce(float(value), op=MPI.MAX) if NP > 1 else float(value)


def nodes(sp):
    return uw.mpi.comm.allreduce(len(sp._owned)) if NP > 1 else len(sp._owned)


uw.pprint(f"P2 on {NP} rank(s)")

# %% [markdown]
# ## 7a. The same network as before

# %%
def full_sort_receivers(sp):
    """The former receivers: a lexsort of every neighbour row."""
    nn, h, idx = sp.natural_neighbours, sp._height, np.arange(sp.npoints)
    if sp.neighbour_rule == "slope":
        distance = np.linalg.norm(sp.coords[nn] - sp.coords[:, None, :], axis=2)
        slope = np.where(distance > 0, (h[:, None] - h[nn]) / np.where(distance > 0, distance, 1), 0.0)
        slope[~sp.natural_neighbours_mask] = -np.inf
        order = np.lexsort((sp._tie_key[nn], -slope), axis=-1)
    else:
        nh = h[nn]
        nh[~sp.natural_neighbours_mask] = np.finfo(float).max
        order = np.lexsort((sp._tie_key[nn], nh), axis=-1)
    self_rank = np.where(order == 0)[1]
    first = nn[idx, order[:, 0]]
    result = {1: first}
    for n in range(2, sp.downhill_neighbours + 1):
        r = nn[idx, order[:, min(n - 1, order.shape[1] - 1)]]
        r[self_rank < n] = first[self_rank < n]
        result[n] = r
    return result


def former_downhill_matrix(sp):
    """The former assembly: per receiver, a 0/1 adjacency matrix, transposed, scaled and summed."""
    idx = np.arange(sp.npoints)
    indptr = np.arange(sp.npoints + 1, dtype=PETSc.IntType)
    total = None
    for k in range(sp.downhill_neighbours):
        down = sp.down_neighbour[k + 1]
        m = sp._adjacency_matrix_template()
        m.setValuesLocalCSR(indptr, down, np.where(down == idx, 0.0, 1.0))
        m.assemble()
        m.transpose()
        w = sp.gvec.duplicate()
        sp.lvec.setArray(sp.down_weights[k])
        sp.dm.localToGlobal(sp.lvec, w)
        m.diagonalScale(R=w)
        if total is None:
            total = m
        else:
            total.axpy(1.0, m, structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
    return total


rows = []
for rule in ("slope", "height"):
    for N in (1, 2, 3, 4):
        for name, height in (("rough cone", rough_cone), ("terraced (ties)", terraced)):
            sp = surface(0.03, N, height, rule)
            ref = full_sort_receivers(sp)
            o = sp._owned
            same = all(np.array_equal(np.asarray(sp.down_neighbour[n])[o], ref[n][o]) for n in ref)
            same = bool(uw.mpi.comm.allreduce(same, op=MPI.LAND)) if NP > 1 else same
            D = former_downhill_matrix(sp)
            D.axpy(-1.0, sp.downhillMat, structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
            rows.append((rule, N, name, nodes(sp), "yes" if same else "NO", f"{D.norm():.1e}"))
print_table(("rule", "receivers N", "surface", "nodes", "receivers = full sort", "||D - D_former||"), rows)

# %% [markdown]
# Every receiver and every matrix entry is the same as before, on flats too (the
# tie key decides there, exactly as in the sort).

# %% [markdown]
# ## 7b. Cost of one rebuild
#
# `sp._set_height` on a 126k-node rough cone, timed over 6 height changes:
# alternately a uniform scaling (same receivers: the matrices are updated in
# place) and a 0.1 mm noise (some receivers change: full assembly). The stages
# come from `sp.timings`. "Read fields" is the cost of then reading
# `sp.upstream_area` and `sp.slope`, which a run pays only if it uses them.

# %%
# the former rebuild, ms, measured on the same machine: (ranks, N, nodes)
FORMER = {(1, 1, 126294): 330.0, (1, 3, 126294): 458.0, (1, 1, 31731): 82.0, (1, 3, 31731): 107.0,
          (2, 1, 31731): 42.8, (2, 3, 31731): 62.8}
STAGES = ("receivers", "matrices", "upstream area")
spacings = (0.01, 0.005) if NP == 1 else (0.01,)
cost, rows = {}, []
for N in (1, 3):
    for dx in spacings:
        sp = surface(dx, N)
        h = sp._graph_values(sp.topography)
        sp._set_height(h * (1 + 1e-7))
        rebuild, read, stages = [], [], {k: [] for k in STAGES}
        for k in range(6):
            hk = h * (1 + 1e-7 * (k + 2))
            if k % 2:
                hk = hk + 1e-4 * np.sin(37.0 * k + 1000.0 * sp.coords[:, 0] * sp.coords[:, 1])
            uw.mpi.comm.barrier()
            t = time.perf_counter()
            sp._set_height(hk)
            uw.mpi.comm.barrier()
            rebuild.append(time.perf_counter() - t)
            for s in STAGES:
                stages[s].append(sp.timings.get(s, 0.0))
            t = time.perf_counter()
            sp.upstream_area, sp.slope
            uw.mpi.comm.barrier()
            read.append(time.perf_counter() - t)
        n = nodes(sp)
        med = {s: gmax(np.median(v)) for s, v in stages.items()}
        cost[(N, n)] = (gmax(np.median(rebuild)), gmax(np.median(read)), med)
        former = FORMER.get((NP, N, n))
        rows.append((N, n, *(f"{1e3 * med[s]:.1f}" for s in STAGES), f"{1e3 * cost[(N, n)][0]:.1f}",
                     f"{1e3 * cost[(N, n)][1]:.1f}", f"{former:.0f}" if former else "–",
                     f"{former / (1e3 * cost[(N, n)][0]):.1f}×" if former else "–"))
        uw.pprint(f"  7b: N = {N}, {n} nodes done")
print_table(("N", "nodes", "receivers (ms)", "matrices (ms)", "drainage area (ms)", "rebuild total (ms)",
             "read fields (ms)", "former rebuild (ms)", "speed-up"), rows)

# %% [markdown]
# **Measured (2026-11-29; two runs, times vary by ±15 %):**
#
# | | former rebuild | now | + reading `upstream_area` and `slope` |
# |---|---|---|---|
# | 1 rank, 32k nodes, 1 receiver | 82 ms | 15–20 ms (4.0–5.3×) | 21–26 ms |
# | 1 rank, 32k nodes, 3 receivers | 107 ms | 29–30 ms (3.5–3.7×) | 34–36 ms |
# | 1 rank, 126k nodes, 1 receiver | 330 ms | 70–83 ms (4.0–4.7×) | 96–109 ms |
# | 1 rank, 126k nodes, 3 receivers | 458 ms | 119–123 ms (3.7–3.8×) | 143–148 ms |
# | 2 ranks, 32k nodes, 1 receiver | 43 ms | 10–17 ms (2.5–4.2×) | 15–25 ms |
# | 2 ranks, 32k nodes, 3 receivers | 63 ms | 23–32 ms (2.0–2.7×) | 29–38 ms |
#
# The writes into underworld3 variables were half of the former cost; now each
# costs ~1 ms. The receivers are 3× cheaper and the matrices 1.3× (2.5× with
# three receivers); on one rank the drainage area needs one KSP iteration
# instead of 1–50.

# %% [markdown]
# ## 7c. KSP iterations for the drainage area

# %%
rows = []
for N in (1, 3):
    for dx in spacings:
        sp = surface(dx, N)
        for pc in ("ilu", "topological"):
            sp.flow_pc = pc
            _, cold = sp.cumulative_flow(sp.area, return_iterations=True)
            t = time.perf_counter()
            _, cold = sp.cumulative_flow(sp.area, return_iterations=True)
            t_cold = time.perf_counter() - t
            rows.append((N, nodes(sp), pc, cold, f"{1e3 * gmax(t_cold):.1f}"))
print_table(("N", "nodes", "flow_pc", "KSP iterations (cold)", "solve (ms)"), rows)

# %% [markdown]
# **1 rank.** With the exact block solve the KSP converges in one iteration
# whatever the number of receivers. ILU(0) in mesh order needs 1 iteration with
# one receiver on this ring-numbered cone (and is then cheaper: a compiled
# triangular solve against a numpy sweep), but 26–40 with three receivers.
#
# **2 ranks.** Both need 8 (one receiver) and ~40 (three receivers) iterations:
# rivers that run along the partition cut cross it again and again, and each
# crossing costs an iteration whatever the block solve. ILU(0)'s iterations are
# cheaper, so `flow_pc="auto"` uses it on several ranks.

# %% [markdown]
# ## Figure

# %%
if uw.mpi.rank == 0 and cost:
    fig, ax = plt.subplots(figsize=(10, 3.8))
    labels, y = [], 0
    colors = {"receivers": "#1b9e77", "matrices": "#d95f02", "upstream area": "#7570b3", "other": "0.6",
              "read fields": "#e7298a"}
    for (N, n), (total, read, med) in cost.items():
        former = FORMER.get((NP, N, n))
        if former:
            ax.barh(y, former, color="0.85")
            ax.text(former, y, f" {former:.0f} ms", va="center", fontsize=8)
            labels.append(f"former, N = {N}, {n // 1000}k")
            y += 1
        left = 0.0
        for s in STAGES:
            ax.barh(y, 1e3 * med[s], left=left, color=colors[s], label=s if y == 1 else None)
            left += 1e3 * med[s]
        ax.barh(y, 1e3 * total - left, left=left, color=colors["other"], label="other" if y == 1 else None)
        ax.barh(y, 1e3 * read, left=1e3 * total, color=colors["read fields"], label="read fields" if y == 1 else None)
        ax.text(1e3 * (total + read), y, f" {1e3 * total:.0f} (+{1e3 * read:.0f}) ms", va="center", fontsize=8)
        labels.append(f"now, N = {N}, {n // 1000}k")
        y += 1
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(f"wall time per height change (ms), {NP} rank{'s' if NP > 1 else ''}")
    ax.set_title("P2. One network rebuild, before and after section 3.4")
    ax.set_xlim(0, 1.2 * max(max(FORMER.get((NP, N, n), 0.0), 1e3 * (t + r)) for (N, n), (t, r, _) in cost.items()))
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.savefig(f"{out}/P2_rebuild_cost_np{NP}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
