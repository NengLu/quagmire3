# %% [markdown]
# # Benchmark 6: the IDA-style KSP flow solver against Quagmire's cascade
#
# `sp.cumulative_flow` computes upstream integrals,
# $\mathbf a = (\mathbf I - \mathbf D)^{-1}\mathbf v$: the drainage area, the discharge
# and the sediment flux. It is called several times per time step. uwsp now has
# two solvers:
#
# | `flow_solver` | Algorithm | Iterations |
# |---|---|---|
# | `"cascade"` (Quagmire) | $\sum_n \mathbf D^n \mathbf v$: one mat-vec per hop downhill (unpreconditioned Richardson) | the longest flow path, in hops; grows as $1/\Delta x$ |
# | `"ksp"` (default) | PETSc Richardson + block-Jacobi ILU(0) on $(\mathbf I - \mathbf D)\mathbf a = \mathbf v$ (IDA, Richardson et al. 2014), warm-started from the previous solution of the same quantity | set by the preconditioner |
#
# The two solve the same equations. This benchmark measures:
#
# - **6a. Agreement:** KSP against cascade, down- and uphill, for 1–3 receivers.
# - **6b. Cost against mesh size:** iterations and wall time for the drainage
#   area of the B1.2 dome, from 8k to 250k nodes.
# - **6c. In a landscape-evolution run:** the 100 kyr dome erosion of B1.2, with
#   - the cascade;
#   - KSP started from zero (cold);
#   - KSP warm-started from the previous step.
#
#   Time spent in `cumulative_flow`, total run time, and whether the three
#   landscapes agree.
#
# Run it on 1 and on several ranks (`mpiexec -n 2 python B6-FlowSolver.py`). Times
# are wall-clock times on the machine at hand; the iteration counts do not depend
# on it.

# %%
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import underworld3 as uw
from benchmark_utils import disc_points, make_surface, print_table, fig_dir     # also puts uwsp on the path
from uwsp import ErosionDepositionPrecipitation
from mpi4py import MPI

out = fig_dir()
NP = uw.mpi.size
R = 100.0e3


def dome(x, y, seed=3):
    """The B1.2 dome: a 900 m plateau, a corrugated piedmont, 1 m of noise."""
    r, theta = np.hypot(x, y) / R, np.arctan2(y, x)
    plateau = 450.0 * (1.0 - np.tanh((r - 0.42) / 0.08))
    piedmont = 300.0 * (1.0 - r)
    valleys = 0.5 * piedmont * np.where(r > 0.5, np.sin(np.pi * (r - 0.5) / 0.5), 0.0) * 0.5 * (1.0 + np.cos(16.0 * theta))
    # 1 m of noise that depends on the position only, so that every partition sees the same surface
    noise = np.mod(np.sin(12.9898 * x / 1000.0 + 78.233 * y / 1000.0 + seed) * 43758.5453, 1.0)
    return plateau + piedmont - valleys + noise * (r < 0.999)


def surface(dx, N):
    x, y = disc_points(R, dx, jitter=0.5)
    sp = make_surface(x, y, np.hypot(x, y) > R * (1 - 1e-9), dome, downhill_neighbours=N, neighbour_rule="slope")
    for _ in range(50):
        if sp.identify_global_low_points(ref_height=-1.0e300) == 0:
            break
        sp.low_points_swamp_fill(ref_height=-1.0e300)
    return sp


def gmax(value):
    return uw.mpi.comm.allreduce(float(value), op=MPI.MAX) if NP > 1 else float(value)


def nodes(sp):
    return uw.mpi.comm.allreduce(len(sp._owned)) if NP > 1 else len(sp._owned)


def timed(fn, repeat=3):
    """Median wall time of ``fn()`` over ``repeat`` calls (synchronised), and its last result."""
    times = []
    for _ in range(repeat):
        uw.mpi.comm.barrier()
        t = time.perf_counter()
        result = fn()
        uw.mpi.comm.barrier()
        times.append(time.perf_counter() - t)
    return float(np.median(times)), result


uw.pprint(f"B6 on {NP} rank(s)")

# %% [markdown]
# ## 6a. Agreement
#
# The cascade stops when the flux still in transit is below $10^{-8}$ of the
# largest value. The KSP solve stops at a relative residual of $10^{-12}$. The
# difference measures the cascade's own truncation.

# %%
rows = []
for N in (1, 2, 3):
    sp = surface(2000.0, N)
    v = np.asarray(sp.area) * (1.0 + (np.asarray(sp.coords)[:, 0] / R) ** 2)
    for uphill in (False, True):
        a, its = sp.cumulative_flow(v, uphill=uphill, return_iterations=True, method="ksp")
        b, hops = sp.cumulative_flow(v, uphill=uphill, return_iterations=True, method="cascade")
        o = sp._owned
        diff = gmax(np.max(np.abs(a[o] - b[o]))) / gmax(np.max(np.abs(b[o])))
        rows.append((N, "uphill" if uphill else "downhill", hops, its, f"{diff:.1e}"))
print_table(("receivers", "direction", "cascade mat-vecs", "KSP iterations", "max |KSP - cascade| / max"), rows)

# %% [markdown]
# ## 6b. Cost against mesh size (drainage area, cold start)

# %%
# the 350 m surface (258k nodes) is left out in parallel: building it (mesh_from_points and the node
# graph, not the flow solver) takes many minutes on 2 ranks
spacings = (2000.0, 1000.0, 500.0, 350.0) if NP == 1 else (2000.0, 1000.0, 500.0)
cost_rows, cost = [], {}
for N in (1, 3):
    for dx in spacings:
        sp = surface(dx, N)
        area = np.asarray(sp.area)
        t_c, (_, hops) = timed(lambda: sp.cumulative_flow(area, return_iterations=True, method="cascade"))
        t_k, (_, its) = timed(lambda: sp.cumulative_flow(area, return_iterations=True, method="ksp"))
        n = nodes(sp)
        cost[(N, dx)] = (n, hops, its, t_c, t_k)
        cost_rows.append((N, f"{dx / 1e3:.2f}", n, hops, its, f"{t_c * 1e3:.1f}", f"{t_k * 1e3:.1f}", f"{t_c / t_k:.1f}"))
        uw.pprint(f"  6b: N = {N}, dx = {dx:.0f} m done")
        del sp
print_table(("receivers", "dx (km)", "nodes", "cascade mat-vecs", "KSP its", "cascade (ms)", "KSP (ms)", "speed-up"),
            cost_rows)

# %% [markdown]
# **Cascade.** One mat-vec per hop of the longest river, so its iterations grow
# as $1/\Delta x$: about $\sqrt{\text{nodes}}$ (75 → 308 here).
#
# **Preconditioned solve.** Its iterations grow much more slowly (4 → 22 with one
# receiver). ILU(0) with uwsp's ring-wise node numbering is close to, but not
# exactly, a flow-ordered triangular solve. It is fastest with one receiver;
# two or three receivers make the factor less exact and need more iterations.
#
# **In parallel.** The blocks are cut at partition boundaries, so iterations also
# grow with the number of times a river crosses one.
#
# **Next step.** Ordering each block topologically (hybrid IDA) would make the
# local solve exact.

# %% [markdown]
# ## 6c. A landscape-evolution run
#
# The B1.2 dome: 1 km spacing, one receiver, $E = 10^{-5}(PA)^{1/2}S$, 100 kyr,
# half of `estimate_dt()` per step. Every step calls `cumulative_flow` eight times:
#
# - the drainage area after each rebuild of the network (two per mid-point step);
# - the discharge and the sediment flux in each of the two rate evaluations;
# - `estimate_dt()` evaluates the rates once more (discharge and sediment flux).
#
# The calls are timed by wrapping `sp.cumulative_flow`.

# %%
def landscape_run(solver, warm, N=1, dx=1000.0, t_end=100.0e3):
    sp = surface(dx, N)
    sp.flow_solver = solver
    sp.flow_warm_start = warm
    ed = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=0.5, n=1.0, d=0.0, erodibility=1.0e-5)
    spent = {"time": 0.0, "calls": 0, "its": []}
    plain = sp.cumulative_flow

    def counted(vector, **kw):
        kw["return_iterations"] = True
        t = time.perf_counter()
        flow, its = plain(vector, **kw)
        spent["time"] += time.perf_counter() - t
        spent["calls"] += 1
        spent["its"].append(its)
        return flow

    sp.cumulative_flow = counted
    h0 = sp._graph_values(sp.topography).copy()
    uw.mpi.comm.barrier()
    start = time.perf_counter()
    t, steps = 0.0, 0
    while t < t_end - 1.0e-6:
        dt = min(0.5 * ed.estimate_dt(), t_end - t)
        ed.solve(timestep=dt)
        t += dt
        steps += 1
    uw.mpi.comm.barrier()
    total = time.perf_counter() - start
    from benchmark_utils import gather
    c, h = gather(sp, sp.topography)
    eroded = uw.mpi.comm.allreduce(float(np.sum(((h0 - sp._graph_values(sp.topography)) * sp.area)[sp._owned])))
    return {"steps": steps, "total": total, "flow": gmax(spent["time"]), "calls": spent["calls"],
            "its": np.array(spent["its"]), "c": c, "h": h, "eroded": eroded, "fallbacks": sp.flow_stats["fallbacks"]}


runs = {}
for label, solver, warm in (("cascade (Quagmire)", "cascade", False), ("KSP, cold start", "ksp", False),
                            ("KSP, warm start (default)", "ksp", True)):
    runs[label] = landscape_run(solver, warm)
    uw.pprint(f"  6c: {label} done")
ref = runs["cascade (Quagmire)"]
run_rows = []
for label, r in runs.items():
    dh = float(np.max(np.abs(r["h"] - ref["h"])))
    run_rows.append((label, r["steps"], r["calls"], f"{r['its'].mean():.1f}", f"{r['flow']:.2f}",
                     f"{r['total']:.1f}", f"{100 * r['flow'] / r['total']:.0f} %", f"{dh:.1e}",
                     f"{r['eroded'] / ref['eroded'] - 1:+.1e}", r["fallbacks"]))
print_table(("solver", "steps", "calls", "mean its / call", "in cumulative_flow (s)", "run total (s)",
             "share", "max |h - h_cascade| (m)", "eroded vol. vs cascade", "fallbacks"), run_rows)

# %% [markdown]
# **Same result.** The three runs produce the same landscape (heights within
# $10^{-12}$ m) and the same eroded volume.
#
# **Where the time goes.** On 1 and 2 ranks:
#
# | | cascade | KSP, warm start |
# |---|---|---|
# | share of the run spent in `cumulative_flow` | about 40 % | 9–11 % |
# | whole run, 1 rank | 45 s | 30 s |
# | whole run, 2 ranks | 23 s | 16 s |
#
# What remains is mostly the rebuild of the flow network after every height
# change (neighbour sorting, matrix assembly, ILU setup) and the rate evaluations.
#
# **Warm start.** It cuts the mean iterations per call from 8 to 5 (1 rank) and
# from 12 to 6 (2 ranks). The gain in time is small, because the preconditioner
# setup after each rebuild costs about as much as the iterations saved. This is
# the same modest gain that IDA (§6.3) reports while the network is still evolving.

# %% [markdown]
# ## Figures

# %%
if uw.mpi.rank == 0:
    fig, axes = plt.subplots(1, 3, figsize=(19, 4.8), gridspec_kw={"wspace": 0.55})
    ax = axes[0]
    for N, style in ((1, "-"), (3, "--")):
        n = [cost[(N, dx)][0] for dx in spacings]
        ax.loglog(n, [cost[(N, dx)][1] for dx in spacings], "o" + style, color="#d95f02",
                  label=f"cascade mat-vecs, N = {N}")
        ax.loglog(n, [max(cost[(N, dx)][2], 1) for dx in spacings], "s" + style, color="#1b9e77",
                  label=f"KSP iterations, N = {N}")
    ax.set_xlabel("nodes")
    ax.set_ylabel("iterations")
    ax.set_title(f"6b. Iterations for the drainage area ({NP} rank{'s' if NP > 1 else ''})")
    ax.legend(fontsize=8)
    ax = axes[1]
    for N, style in ((1, "-"), (3, "--")):
        n = [cost[(N, dx)][0] for dx in spacings]
        ax.loglog(n, [1e3 * cost[(N, dx)][3] for dx in spacings], "o" + style, color="#d95f02", label=f"cascade, N = {N}")
        ax.loglog(n, [1e3 * cost[(N, dx)][4] for dx in spacings], "s" + style, color="#1b9e77", label=f"KSP, N = {N}")
    ax.set_xlabel("nodes")
    ax.set_ylabel("wall time per solve (ms)")
    ax.set_title("6b. Time for the drainage area")
    ax.legend(fontsize=8)
    ax = axes[2]
    labels = list(runs)
    flow = [runs[k]["flow"] for k in labels]
    other = [runs[k]["total"] - runs[k]["flow"] for k in labels]
    y = np.arange(len(labels))
    ax.barh(y, flow, color="#7570b3", label="cumulative_flow")
    ax.barh(y, other, left=flow, color="#cccccc", label="everything else")
    for k, label in enumerate(labels):
        ax.text(runs[label]["total"], k, f"  {runs[label]['total']:.1f} s", va="center", fontsize=9)
    ax.set_yticks(y, labels)
    ax.set_xlabel("wall time (s)")
    ax.set_title("6c. 100 kyr dome erosion, 1 km nodes")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_xlim(0, 1.25 * max(r["total"] for r in runs.values()))
    fig.savefig(f"{out}/B6_flow_solver_np{NP}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
