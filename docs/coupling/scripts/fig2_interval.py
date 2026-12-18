"""Fig 2: one coupling interval (SurfaceCoupler.step), and what move / erode do to a profile."""
import numpy as np
import matplotlib.pyplot as plt
from style import *

fig = plt.figure(figsize=(13, 8.0))
fig.text(0.012, 0.965, "One coupling interval: a TM step, then a sub-stepped LEM step", fontsize=13,
         weight="bold", color=TXT)
fig.text(0.012, 0.938, "Coupler-TMnLEM (SurfaceCoupler(mesh, velocity, surface, feedback, every=1)): .step(dt) after each TM step",
         fontsize=9, color=TXT2)

# ---------------- (a) timeline
ax = fig.add_axes([0.02, 0.47, 0.96, 0.45]); ax.set_xlim(-0.012, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.text(0.0, 0.99, "a   Order of operations: the LEM sub-steps, not the TM", fontsize=10,
        weight="bold", color=TXT, va="top")

def tect(x, y, label, w=0.09):
    box(ax, x, y - 0.065, w, 0.13, label, fc="#eef4fc", ec="#9cc2ee", fs=7.4)

def surf(x, y, w, head, nsub):
    box(ax, x, y - 0.085, w, 0.17, "", fc="#fff4ec", ec="#f7b58f")
    ax.text(x + 0.008, y + 0.045, head, fontsize=7.6, color=TXT, va="center")
    ticks = np.linspace(x + 0.012, x + w - 0.012, nsub)
    ax.vlines(ticks, y - 0.055, y - 0.005, color=RANK[1], lw=1.0)
    ax.text(x + w / 2, y - 0.072, f"erode(Δt): adaptive sub-steps ≤ ½·estimate_dt", fontsize=6.9, color=TXT2,
            ha="center", va="center")

def feed(x, y, text="update_feedback()\nh → TM"):
    box(ax, x, y - 0.065, 0.12, 0.13, text, fc="#f2f8f2", ec="#9fd3a8", fs=7.4)

# lane 1: the default, every = 1
y = 0.76
ax.text(0.0, y + 0.10, "every = 1  (default)", fontsize=9, weight="bold", color=TXT2)
tect(0.0, y, "TM step\nStokes solve\nsample v")
arrow(ax, (0.095, y), (0.13, y))
surf(0.135, y, 0.37, "move(v_h, v·n, dt), then erode(dt) → Δh_SP", 26)
arrow(ax, (0.51, y), (0.545, y))
feed(0.55, y)
arrow(ax, (0.675, y), (0.71, y))
tect(0.715, y, "next TM\nstep …", w=0.07)
ax.text(0.80, y, "Δt = dt: one LEM interval per\nTM step; the LEM divides it into\nas many sub-steps as its own\nstability limit needs",
        fontsize=7.6, color=TXT2, va="center")

# lane 2: every = N
y = 0.44
ax.text(0.0, y + 0.10, "every = N  (optional, here N = 3)", fontsize=9, weight="bold", color=TXT2)
for k in range(3):
    tect(0.0 + k * 0.105, y, f"TM step {k + 1}\nsample v\nD += v·dt", w=0.085)
arrow(ax, (0.295, y), (0.33, y))
surf(0.335, y, 0.29, "v̄ = D/Δt;  move(v̄_h, v̄·n, Δt), erode(Δt)", 34)
arrow(ax, (0.63, y), (0.665, y))
feed(0.67, y)
ax.text(0.805, y, "Δt = 3 dt. Only if the TM dt is far\nbelow the LEM time scale (Courant- or\nelastic-limited): fewer network rebuilds,\ntransfers and feedback updates",
        fontsize=7.6, color=TXT2, va="center")

# lane 3: ALE
y = 0.12
ax.text(0.0, y + 0.10, "ALE (any every)", fontsize=9, weight="bold", color=TXT2)
for k in range(3):
    box(ax, 0.0 + k * 0.105, y - 0.065, 0.085, 0.13, f"TM step {k + 1}\nLEM.move(v, dt)\nmesh.deform",
        fc="#eef4fc", ec="#9cc2ee", fs=7.4)
arrow(ax, (0.295, y), (0.33, y))
surf(0.335, y, 0.29, "erode(Δt) only: LEM surface already moved", 34)
arrow(ax, (0.63, y), (0.665, y))
feed(0.67, y)
ax.text(0.805, y, "The TM mesh follows the LEM surface: it is\nmoved and the mesh deformed after every TM\nstep (follows_flow); the LEM processes still\nrun once per interval",
        fontsize=7.6, color=TXT2, va="center")

# ---------------- (b) profile: move then erode (1-D illustration, computed)
x = np.linspace(0, 1, 401); dx = x[1] - x[0]
h0 = 0.05 + 0.10 * np.exp(-((x - 0.35) / 0.08) ** 2)
v_h, dt = 0.15, 1.0
uplift = 0.08 * np.exp(-((x - 0.62) / 0.12) ** 2)
h_move = np.interp(x - v_h * dt, x, h0) + uplift * dt          # semi-Lagrangian foot + uplift
h_move[[0, -1]] = h0[[0, -1]]                                   # base level fixed
h = h_move.copy(); kappa = 2.0e-3
nsub = int(np.ceil(kappa * dt / (0.4 * dx * dx)))
for _ in range(nsub):                                           # hillslope diffusion, Dirichlet ends
    h[1:-1] += kappa * dt / nsub * (h[2:] - 2 * h[1:-1] + h[:-2]) / dx ** 2
dh = h - h_move

ax1 = fig.add_axes([0.06, 0.10, 0.42, 0.33])
ax1.plot(x, h0, color=TXT2, lw=1.6, ls="--", label="h at the start of the interval")
ax1.plot(x, h_move, color=RANK[0], lw=2, label="after move: h(x − v̄_h Δt) + v̄·n Δt")
ax1.plot(x, h, color=RANK[1], lw=2, label="after erode (here: diffusion)")
ax1.fill_between(x, 0, uplift * dt, color=RANK[0], alpha=0.12, lw=0)
ax1.text(0.62, 0.012, "uplift v̄·n Δt", ha="center", fontsize=8, color=TXT2)
ax1.annotate("", xy=(0.50, 0.163), xytext=(0.35, 0.163), arrowprops=dict(arrowstyle="-|>", color=TXT2, lw=1))
ax1.text(0.425, 0.17, "v̄_h Δt", ha="center", fontsize=8, color=TXT2)
ax1.set_xlim(0, 1); ax1.set_ylim(0, 0.22); ax1.set_xlabel("x"); ax1.set_ylabel("elevation h")
ax1.legend(loc="upper right")
ax1.set_title("b   move, then erode (1-D sketch, computed)", pad=8)
ax1.grid(axis="y", color=GRID, lw=0.6)

ax2 = fig.add_axes([0.56, 0.10, 0.40, 0.33])
ax2.axhline(0, color="#999999", lw=0.8)
ax2.fill_between(x, 0, dh, where=dh < 0, color=RANK[1], alpha=0.85, lw=0, label="lowered (erosion)")
ax2.fill_between(x, 0, dh, where=dh >= 0, color=RANK[0], alpha=0.85, lw=0, label="raised (deposition, infill)")
ax2.set_xlim(0, 1); ax2.set_xlabel("x"); ax2.set_ylabel("Δh_SP")
ax2.legend(loc="upper right")
ax2.set_title("c   Δh_SP = erode(Δt): the LEM's change only", pad=8)
ax2.grid(axis="y", color=GRID, lw=0.6)
vol = np.trapezoid(dh, x)
fig.text(0.56, 0.005, f"∫Δh_SP dA = {vol:+.1e}: the budget's volume_change\n(here: diffusion out through the fixed base level). Uplift and advection are not in Δh_SP.",
         fontsize=8, color=TXT2, va="bottom")
fig.savefig(f"{OUT}/fig2_coupling_interval.png")
print(nsub, vol)
