"""Fig 4: the two meshes are partitioned independently; SurfaceInterpolator routes points between them.

The routing below re-implements transfer.SurfaceInterpolator's rules on a sketch geometry:
bounding boxes of each rank's local cells (owned + overlap), candidates = ranks whose box holds the point,
score = smallest barycentric coordinate in the best local cell, best score wins, ties to the lowest rank.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.patches import Rectangle
from style import *
from fig3_resolutions import sp, S_d, T_d   # same meshes as Fig 3

NR = 3
rng = np.random.default_rng(7)
S = mtri.Triangulation(sp[:, 0], sp[:, 1])
tx, ty = np.meshgrid(np.arange(0, 2 + 1e-9, T_d), np.arange(0, 1 + 1e-9, T_d))
T = mtri.Triangulation(tx.ravel(), ty.ravel())
tp = np.column_stack((T.x, T.y))

# --- partitions: tectonic mesh in x-slabs (its own partitioner), surface mesh in angular sectors (another one)
def t_rank(c):
    return np.minimum((c[:, 0] / (2.0 / NR)).astype(int), NR - 1)

centre = np.array([1.08, 0.42])
def s_rank_of(c):
    ang = np.mod(np.arctan2(c[:, 1] - centre[1], (c[:, 0] - centre[0]) / 2.0) + 0.6, 2 * np.pi)
    return np.minimum((ang / (2 * np.pi / NR)).astype(int), NR - 1)

S_cent = sp[S.triangles].mean(axis=1)
S_cell_rank = s_rank_of(S_cent)
T_cell_rank = t_rank(tp[T.triangles].mean(axis=1))
# vertex owner: rank of its lowest-numbered cell (PETSc picks one owner per shared point)
def owners(tris, cell_rank, n):
    own = np.full(n, NR)
    for c, r in enumerate(cell_rank):
        own[tris[c]] = np.minimum(own[tris[c]], r)
    return own
S_own = owners(S.triangles, S_cell_rank, len(sp))
T_own = owners(T.triangles, T_cell_rank, len(tp))

# local cells of each surface rank: its cells + one layer of overlap (cells touching its owned vertices)
local = [np.flatnonzero((S_cell_rank == r) | np.isin(S.triangles, np.flatnonzero(S_own == r)).any(axis=1))
         for r in range(NR)]
pad = 1e-8
boxes = [np.r_[sp[np.unique(S.triangles[c])].min(0) - pad, sp[np.unique(S.triangles[c])].max(0) + pad] for c in local]

def locate(points, cells):
    """Best score (smallest barycentric coordinate) of each point over the given cells."""
    a, b, c = (sp[S.triangles[cells, k]] for k in range(3))
    v0, v1 = b - a, c - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    den = d00 * d11 - d01 ** 2
    best = np.full(len(points), -np.inf)
    for i, p in enumerate(points):
        v2 = p - a
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        l1 = (d11 * d20 - d01 * d21) / den
        l2 = (d00 * d21 - d01 * d20) / den
        best[i] = np.minimum(np.minimum(1 - l1 - l2, l1), l2).max()
    return best

# queries: the tectonic top vertices (S -> T), held by their tectonic owner
q, q_from = tp, T_own
sent = np.zeros((NR, NR), int); kept = np.zeros((NR, NR), int)
winner = np.full(len(q), -1); n_cand = np.zeros(len(q), int)
best = np.full(len(q), -np.inf)
for r in range(NR):                                   # ascending: a tie keeps the lower rank
    lo, hi = boxes[r][:2], boxes[r][2:]
    held = np.flatnonzero(((q >= lo) & (q <= hi)).all(1))
    n_cand[held] += 1
    np.add.at(sent, (q_from[held], r), 1)
    s = locate(q[held], local[r])
    better = s > best[held] + 1e-12
    best[held[better]] = s[better]; winner[held[better]] = r
np.add.at(kept, (q_from, winner), 1)

# the other way (T -> S): surface nodes, held by their surface owner, sampled in the tectonic mesh
T_local = [np.flatnonzero((T_cell_rank == r) | np.isin(T.triangles, np.flatnonzero(T_own == r)).any(axis=1)) for r in range(NR)]
TS = np.zeros((NR, NR), int)
tf = T.get_trifinder()
np.add.at(TS, (S_own, T_cell_rank[tf(sp[:, 0], sp[:, 1])]), 1)

# ======================= figure
fig = plt.figure(figsize=(13, 9.4))
fig.text(0.012, 0.972, "In parallel: TM and LEM meshes, two partitions, one set of MPI ranks", fontsize=13, weight="bold", color=TXT)
fig.text(0.012, 0.948, "Each rank owns a piece of the TM mesh AND a different piece of the LEM mesh. "
         "Sketch with 3 ranks; the routing is SurfaceInterpolator's rules, run on these meshes.", fontsize=9, color=TXT2)

def mesh_panel(rect, title):
    ax = fig.add_axes(rect); ax.set_xlim(-0.07, 2.07); ax.set_ylim(-0.07, 1.07); ax.set_aspect("equal")
    ax.set_xticks([0, 1, 2]); ax.set_yticks([0, 1]); ax.set_title(title, pad=6)
    return ax

def rank_legend(ax):
    for r in range(NR):
        ax.fill([], [], color=RANK[r], alpha=0.5, label=f"rank {r}")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.08), ncol=3, fontsize=8)

# (a) tectonic partition
ax = mesh_panel([0.04, 0.635, 0.29, 0.27], "a   TM mesh (coarse), its partition")
for c, r in enumerate(T_cell_rank):
    ax.fill(*tp[T.triangles[c]].T, color=RANK[r], alpha=0.30, lw=0)
ax.triplot(T, color=T_LINE, lw=1.0)
ax.scatter(*tp.T, s=26, c=[RANK[r] for r in T_own], edgecolors="white", linewidths=0.8, zorder=4)
rank_legend(ax)

# (b) surface partition + local (overlap) cells + bounding boxes
ax = mesh_panel([0.37, 0.635, 0.29, 0.27], "b   LEM mesh (fine), another partition")
for c, r in enumerate(S_cell_rank):
    ax.fill(*sp[S.triangles[c]].T, color=RANK[r], alpha=0.30, lw=0)
ax.triplot(S, color="#ffffff", lw=0.35)
for r in range(NR):
    ghost = np.setdiff1d(local[r], np.flatnonzero(S_cell_rank == r))
    for c in ghost:
        ax.fill(*sp[S.triangles[c]].T, fc="none", ec=RANK[r], lw=0.5, hatch="////", alpha=0.9)
    lo, hi = boxes[r][:2], boxes[r][2:]
    ax.add_patch(Rectangle(lo, *(hi - lo), fc="none", ec=RANK[r], lw=1.6, ls=(0, (4, 2))))
ax.text(1.0, -0.24, "hatched: overlap cells (ghosts) each rank also holds;\ndashed: bounding box of each rank's local cells",
        ha="center", va="top", fontsize=7.5, color=TXT2)

# (c) routing of the tectonic top vertices
ax = mesh_panel([0.70, 0.635, 0.29, 0.27], "c   Who evaluates each TM vertex")
ax.triplot(S, color=S_LINE, lw=0.3)
for r in range(NR):
    m = q_from == r
    ax.scatter(*q[m].T, s=70, c=RANK[r], edgecolors="none", zorder=3)
    w = winner == r
    ax.scatter(*q[w].T, s=170, facecolors="none", edgecolors=RANK[r], linewidths=2.0, zorder=2)
multi = n_cand > 1
ax.scatter(*q[multi].T, s=10, c="white", zorder=4)
ax.text(1.0, -0.24, "fill: TM owner (asks)   ring: LEM rank that answers\nwhite dot: inside two or more boxes, best score wins",
        ha="center", va="top", fontsize=7.5, color=TXT2)

# (d) communication matrices
def matrix(rect, M, title, note, cmap_hex):
    ax = fig.add_axes(rect)
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("m", ["#ffffff", cmap_hex])
    ax.imshow(M, cmap=cm, vmin=0, vmax=max(M.max(), 1))
    for i in range(NR):
        for j in range(NR):
            ax.text(j, i, f"{M[i, j]}", ha="center", va="center", fontsize=10,
                    color="white" if M[i, j] > 0.6 * M.max() else TXT)
    ax.set_xticks(range(NR)); ax.set_yticks(range(NR))
    ax.set_xticklabels([f"{r}" for r in range(NR)]); ax.set_yticklabels([f"{r}" for r in range(NR)])
    ax.tick_params(length=0)
    for sname in ax.spines: ax.spines[sname].set_visible(False)
    ax.set_title(title, pad=6, fontsize=9.5)
    ax.text(0.5, -0.16, note, transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color=TXT2)
    return ax

ax = matrix([0.05, 0.33, 0.19, 0.20], sent, "d   LEM → TM: points sent", "rows: TM rank (asks)\ncols: LEM rank (box holds it)", "#4d4d4d")
ax.set_ylabel("TM rank")
ax = matrix([0.29, 0.33, 0.19, 0.20], kept, "e   LEM → TM: points answered", "after the best-score vote:\neach point has one answering rank", "#4d4d4d")
rootM = np.zeros((NR, NR), int); rootM[:, 0] = np.bincount(q_from, minlength=NR)
ax = matrix([0.53, 0.33, 0.19, 0.20], rootM, "f   LEM → TM, placement \"root\"", "fastscape / landlab on rank 0:\nevery query goes to rank 0", "#4d4d4d")
ax = matrix([0.77, 0.33, 0.19, 0.20], TS, "g   TM → LEM: velocity samples", "rows: LEM rank (asks)\ncols: TM rank (holds the cell)\nglobal_evaluate, uw3's own routing", "#4d4d4d")
ax.set_ylabel("LEM rank")

# (h) the protocol, as steps
ax = fig.add_axes([0.02, 0.015, 0.96, 0.17]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.text(0.0, 0.98, "SurfaceInterpolator(locator, points): built once per set of points, reused every interval",
        fontsize=10, weight="bold", color=TXT, va="top")
steps = [("1  allgather", "each rank's bounding box\nof its local LEM cells"),
         ("2  alltoall", "send each point to the ranks\nwhose box holds it; they\nlocate it: score = min λ"),
         ("3  vote", "best score wins, ties to the\nlowest rank; no box: nearest\nLEM point (outside flag)"),
         ("4  cache", "answering rank keeps the cell's\nvertices and weights λ;\nasker keeps where to put it"),
         ("apply(values)", "ghosts refreshed (to_triangulation:\nlocalToGlobal + globalToLocal),\nΣλh on the answering rank,\none alltoall back")]
for i, (head, body) in enumerate(steps):
    x = 0.0 + i * 0.2
    last = i == 4
    box(ax, x, 0.02, 0.17, 0.72, "", fc="#fff4ec" if last else "#f4f4f4", ec="#f7b58f" if last else "#cfcfcf")
    ax.text(x + 0.012, 0.64, head, fontsize=9, weight="bold", color=TXT, va="center")
    ax.text(x + 0.012, 0.30, body, fontsize=8, color=TXT, va="center", linespacing=1.3)
    if i < 4:
        arrow(ax, (x + 0.172, 0.38), (x + 0.2, 0.38), lw=1.2)
fig.text(0.02, 0.215, "Result does not depend on the number of ranks or the partition (tests D: 1/2/4 ranks agree to 1e-8 in a box, 1e-12 on a sphere).",
         ha="left", fontsize=8, color=TXT2)
fig.savefig(f"{OUT}/fig4_coupling_parallel.png")
print(sent, kept, TS, sep="\n")
