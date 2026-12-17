# %% [markdown]
# # NM5: erosion–deposition (Yuan et al. 2019 / Davy & Lague 2009) — quagmire3, Landlab and the analytic law
#
# goSPL and FastScape (Yuan et al. 2019) add continental deposition to the stream
# power law, with a dimensionless coefficient $G$. Landlab's `ErosionDeposition`
# does the same with a settling velocity $v_s$ (Davy & Lague 2009).
#
# $$\partial_t h = U - K A^m S^n + D, \qquad D = G\,\frac{Q_s}{Q}\quad(\text{Landlab: } v_s Q_s/Q),$$
#
# where $Q = PA$ is the water flux and $Q_s$ the sediment flux.
#
# **Analytic steady state.** At steady state all the uplifted rock leaves the
# domain, so $Q_s = U A$ and $D = G U / P$. The erosion rate must then be
# $U(1 + G/P)$, and the slope–area law steepens by the factor $1 + G$ (for $P = 1$):
#
# $$S = (1 + G)\,\frac{U}{K}\,A^{-m} .$$
#
# Deposition makes the steady landscape $1 + G$ times higher (Yuan et al. 2019).
#
# **Runs.** A 50 km square, uplifted, with all edges at base level and $m = 0.5$, $n = 1$:
#
# - **quagmire3:** `ErosionDepositionPrecipitation(G=...)`, explicit, on the triangulated raster;
# - **Landlab:** `FlowAccumulator(D8)` + `ErosionDeposition(v_s=G)`, on the raster.
#
# Each runs to steady state for $G$ = 0, 1 and 3 ($v_s = 10^{-6}$ stands in for 0 in
# Landlab). Measures: the fitted steady $k_s$ and the maximum height, as ratios to
# the $G = 0$ run of the same code, against $1 + G$.

# %%
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nm_utils import raster_points, quagmire3_on_points, Timer, print_table, FIG_DIR, steady_state_law, fill_pits
from quagmire3 import ErosionDepositionPrecipitation

L, NX = 50.0e3, 51
DX = L / (NX - 1)
U, K, M, N = 1.0e-3, 1.0e-5, 0.5, 1.0
GS = (0.0, 1.0, 3.0)
x, y = raster_points(NX, NX, DX)
edge = (x < 1) | (y < 1) | (x > L - 1) | (y > L - 1)
noise = np.where(edge, 0.0, np.random.default_rng(3).random(x.size))


def run_quagmire3(G, t_max=40.0e6):
    sp, order = quagmire3_on_points(x, y, edge, lambda xx, yy: np.zeros_like(xx), downhill_neighbours=1,
                               neighbour_rule="slope")
    h = np.zeros(sp.npoints)
    h[order] = noise
    sp._set_height(h)
    fill_pits(sp)
    ed = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=M, n=N, d=0.0, erodibility=K, G=G,
                                        uplift=U * sp.mask.sym[0])
    t, steps, timer = 0.0, 0, Timer()
    with timer:
        while t < t_max:
            h_old = sp._graph_values(sp.topography).copy()
            dt = 0.5 * ed.estimate_dt()
            ed.solve(timestep=dt)
            fill_pits(sp)                    # no sink routing in quagmire3's erosion models
            t += dt
            steps += 1
            if np.max(np.abs(sp._graph_values(sp.topography) - h_old)) / dt < 1e-3 * U:
                break
    ed.update_rates()
    A, S = sp._graph_values(ed.discharge), ed.slope_values()
    core = np.asarray(sp.bmask) & (A > 10 * DX**2)
    ks, theta = steady_state_law(A, S, core)
    h = sp._graph_values(sp.topography)
    law = np.median(np.abs(K * A[core] ** M * S[core] / ((1 + G) * U) - 1))
    return {"ks": ks, "theta": theta, "hmax": h.max(), "steps": steps, "t": t, "time": timer.total, "law": law,
            "A": A[core], "S": S[core]}


def run_landlab(G, t_max=40.0e6, dt=5.0e3):
    from landlab import RasterModelGrid
    from landlab.components import FlowAccumulator, ErosionDeposition
    grid = RasterModelGrid((NX, NX), xy_spacing=DX)
    z = grid.add_zeros("topographic__elevation", at="node")
    z[:] = noise
    fa = FlowAccumulator(grid, flow_director="D8")
    ed = ErosionDeposition(grid, K=K, v_s=max(G, 1e-6), m_sp=M, n_sp=N, solver="adaptive")
    t, steps, timer = 0.0, 0, Timer()
    core = grid.core_nodes
    with timer:
        while t < t_max:
            z_old = z.copy()
            z[core] += U * dt
            fa.run_one_step()
            ed.run_one_step(dt)
            t += dt
            steps += 1
            if np.max(np.abs(z - z_old)) / dt < 1e-3 * U:
                break
    fa.run_one_step()
    A = grid.at_node["drainage_area"]
    S = grid.at_node["topographic__steepest_slope"]
    mask = np.zeros(grid.number_of_nodes, bool)
    mask[core] = True
    mask &= A > 10 * DX**2
    ks, theta = steady_state_law(A, S, mask)
    law = np.median(np.abs(K * A[mask] ** M * S[mask] / ((1 + G) * U) - 1))
    return {"ks": ks, "theta": theta, "hmax": z.max(), "steps": steps, "t": t, "time": timer.total, "law": law,
            "A": A[mask], "S": S[mask]}


# %%
res = {}
for G in GS:
    res[("quagmire3", G)] = run_quagmire3(G)
    res[("Landlab", G)] = run_landlab(G)
rows = []
for (code, G), r in res.items():
    r0 = res[(code, 0.0)]
    rows.append((code, G, r["steps"], f"{r['t'] / 1e6:.1f}", f"{r['time']:.0f}", f"{r['theta']:.3f}",
                 f"{r['ks'] / r0['ks']:.3f}", f"{r['hmax'] / r0['hmax']:.3f}", f"{1 + G:.0f}",
                 f"{r['law']:.1e}"))
print_table(("code", "G (v_s)", "steps", "t to steady (Myr)", "wall (s)", "theta fit", "k_s / k_s(G=0)",
             "max h / max h(G=0)", "analytic 1+G", "median |K A^m S / ((1+G) U) - 1|"), rows)

# %% [markdown]
# **The law holds node by node in both codes.** The last column is the median of
# $|K A^m S/((1+G)U) - 1|$ over the channel nodes. It is 1e-15 – 2e-6 in quagmire3 and
# 1e-6 – 6e-6 in Landlab, for every $G$. Both are exactly the steady state of
# Yuan et al. (2019), and they confirm $G \equiv v_s$ for unit runoff:
# FastScape/goSPL's $G$ and Landlab's Davy & Lague $v_s$ are the same parameter.
#
# **Relief.** It grows with $1 + G$: by 2.04 and 4.23 in quagmire3, and by 2.20 and 4.06
# in Landlab. The growth is not exact because the network geometry changes with
# $G$.
#
# **The fitted $k_s$ ratio.** It is exactly $1 + G$ in quagmire3 (2.000, 4.000). In
# Landlab it is not (1.58, 2.75), because the D8 slope–area cloud gives a biased
# fitted $\theta$ (0.51–0.53 instead of 0.50); the node-by-node law above is the
# cleaner measure.
#
# **Response time.** It grows with $G$ (5 → 9 → 17 Myr in quagmire3; 3 → 6 → 15 Myr in
# Landlab). The steady erosion rate is $(1 + G)$ times the uplift, but the landscape
# has to build $1 + G$ times more relief first.
#
# **Cost.** Landlab takes 13–15 s per run with 5 kyr steps on 2.6k nodes; quagmire3
# takes 22–86 s (180–470 s before the faster rebuild of 2026-11-29).

# %% [markdown]
# ## Figure

# %%
fig, ax = plt.subplots(figsize=(6.5, 4.8))
AA = np.logspace(np.log10(10 * DX**2), np.log10(L**2 / 4), 50)
for (code, G), r in res.items():
    ax.loglog(r["A"], r["S"], "." if code == "quagmire3" else "x", ms=2, alpha=0.4,
              color={0.0: "#1b9e77", 1.0: "#d95f02", 3.0: "#7570b3"}[G], label=f"{code}, G = {G:g}")
for G in GS:
    ax.loglog(AA, (1 + G) * U / K * AA ** -M, "k-", lw=0.8)
ax.set_xlabel("drainage area A (m²)")
ax.set_ylabel("slope S")
ax.set_title("NM5. Steady state with deposition: S = (1+G) U/K A^-m (black)")
ax.legend(fontsize=7, ncol=2)
fig.savefig(f"{FIG_DIR}/NM5_erosion_deposition.png", dpi=140, bbox_inches="tight")
plt.close(fig)
