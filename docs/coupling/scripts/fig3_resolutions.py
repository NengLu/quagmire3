"""Fig 3: a fine surface mesh on a coarse tectonic mesh - the two transfers and the three feedbacks."""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import LinearSegmentedColormap
from style import *

rng = np.random.default_rng(3)

# ---------- meshes: fine surface (SP) and coarse tectonic top
def hex_points(x0, x1, y0, y1, d, jitter=0.18):
    pts = []
    for j, y in enumerate(np.arange(y0, y1 + 1e-9, d * np.sqrt(3) / 2)):
        xs = np.arange(x0 + (d / 2 if j % 2 else 0), x1 + 1e-9, d)
        pts += [(x, y) for x in xs]
    p = np.array(pts)
    inner = (p[:, 0] > x0 + 1e-9) & (p[:, 0] < x1 - 1e-9) & (p[:, 1] > y0 + 1e-9) & (p[:, 1] < y1 - 1e-9)
    p[inner] += rng.normal(0, jitter * d, (inner.sum(), 2))
    # keep the rectangle's edges straight
    edge = np.concatenate([np.column_stack((np.arange(x0, x1 + 1e-9, d), np.full_like(np.arange(x0, x1 + 1e-9, d), v)))
                           for v in (y0, y1)] + [np.column_stack((np.full_like(np.arange(y0, y1 + 1e-9, d), v), np.arange(y0, y1 + 1e-9, d)))
                                                 for v in (x0, x1)])
    return np.unique(np.round(np.vstack((p[inner], edge)), 9), axis=0)

S_d, T_d = 0.04, 0.25
sp = hex_points(0, 2, 0, 1, S_d)
S = mtri.Triangulation(sp[:, 0], sp[:, 1])
tx, ty = np.meshgrid(np.arange(0, 2 + 1e-9, T_d), np.arange(0, 1 + 1e-9, T_d))
T = mtri.Triangulation(tx.ravel(), ty.ravel())

def surface(x, y):
    """Fine topography: a range with short-wavelength valleys."""
    return (0.10 * np.exp(-((x - 1.0) / 0.35) ** 2) + 0.02 * np.sin(2 * np.pi * x / 0.21) * np.exp(-((x - 1.0) / 0.5) ** 2)
            + 0.01 * np.cos(2 * np.pi * y / 0.4))

h_S = surface(S.x, S.y)
P1 = mtri.LinearTriInterpolator(S, h_S)            # the surface model's P1 field

fig = plt.figure(figsize=(13, 9.6))
fig.text(0.012, 0.972, "Different resolutions: a fine LEM mesh on a coarse tectonic-model (TM) mesh", fontsize=13,
         weight="bold", color=TXT)
fig.text(0.012, 0.948, f"Computed on a sketch geometry: LEM spacing {S_d}, TM spacing {T_d} (≈{T_d / S_d:.0f}×). "
         "Each side keeps its own mesh; only point values cross.", fontsize=9, color=TXT2)

# ---------- (a) plan view, zoom
ax = fig.add_axes([0.04, 0.53, 0.40, 0.38])
ax.triplot(S, color=S_LINE, lw=0.5)
ax.triplot(T, color=T_LINE, lw=1.4)
ax.plot(S.x, S.y, "o", ms=2.2, color="#8a8a8a")
# S -> T: a top vertex of the tectonic mesh located in a surface triangle
q = np.array([1.0, 0.5])
cell = S.get_trifinder()(*q)
tri = S.triangles[cell]
a, b, c = sp[tri]
M = np.array([[b[0] - a[0], c[0] - a[0]], [b[1] - a[1], c[1] - a[1]]])
l1, l2 = np.linalg.solve(M, q - a)
lam = [1 - l1 - l2, l1, l2]
ax.fill(*sp[tri].T, color=RANK[1], alpha=0.35, lw=0)
for k, v in enumerate(sp[tri]):
    d = (v - q) / np.linalg.norm(v - q)
    ax.annotate(f"λ{k} = {lam[k]:.2f}", v, xytext=v + d * 0.05, textcoords="data", fontsize=7.5, color=TXT,
                ha="center", va="center", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"),
                arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6), zorder=6)
ax.plot(*q, "s", ms=8, mfc=RANK[1], mec="white", mew=1.2, zorder=5)
ax.text(0.735, 0.30, "■ TM top vertex: h = Σ λₖ hₖ from the\n   LEM triangle that contains it (LEM → TM)", fontsize=8, color=TXT, weight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc"), zorder=7)
# T -> S: a surface node sampled inside a coarse cell
p = sp[np.argmin(np.linalg.norm(sp - [1.17, 0.64], axis=1))]
tcell = T.get_trifinder()(*p)
ax.fill(T.x[T.triangles[tcell]], T.y[T.triangles[tcell]], color=RANK[0], alpha=0.18, lw=0)
ax.plot(*p, "o", ms=8, mfc=RANK[0], mec="white", mew=1.2, zorder=5)
ax.text(0.735, 0.70, "● LEM node: v sampled just under it,\n   in the coarse TM cell (TM → LEM)", fontsize=8, color=TXT,
        weight="bold", va="top", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc"), zorder=7)
ax.set_xlim(0.72, 1.28); ax.set_ylim(0.28, 0.72); ax.set_aspect("equal")
ax.set_xlabel("x"); ax.set_ylabel("y")
ax.set_title("a   Plan view (zoom): the two transfers", pad=8)
ax.plot([], [], color=T_LINE, lw=1.4, label="TM mesh, top (coarse)")
ax.plot([], [], color=S_LINE, lw=1, label="LEM mesh (fine)")
ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.11), ncol=2)

# ---------- (b) section: what each side sees
xs = np.linspace(0, 2, 801); y0 = 0.5
h_fine = np.asarray(P1(xs, np.full_like(xs, y0)))
xv = np.arange(0, 2 + 1e-9, T_d)
h_top = np.interp(xs, xv, np.asarray(P1(xv, np.full_like(xv, y0))))     # ALE top: P1 of h at coarse vertices
ax = fig.add_axes([0.53, 0.60, 0.44, 0.31])
for xx in xv:
    ax.plot([xx, xx], [-0.12, np.interp(xx, xs, h_top)], color="#dddddd", lw=0.8, zorder=0)
ax.fill_between(xs, h_top, h_fine, where=h_fine > h_top, color=RANK[1], alpha=0.25, lw=0,
                label="relief the coarse top cannot carry")
ax.fill_between(xs, h_top, h_fine, where=h_fine <= h_top, color=RANK[0], alpha=0.25, lw=0,
                label="LEM surface below the coarse top")
ax.plot(xs, h_fine, color=RANK[1], lw=2, label="LEM h (fine, P1)")
ax.plot(xs, h_top, color=T_LINE, lw=1.6, label="TM top under ALE (h at coarse vertices)")
ax.plot(xv, np.interp(xv, xs, h_top), "s", ms=5, color=T_LINE)
near = np.abs(S.y - y0) < 0.6 * S_d
xn = S.x[near]; inset = 0.012
zs = np.minimum(surface(xn, S.y[near]), np.interp(xn, xs, h_top)) - inset
ax.plot(xn, zs, "v", ms=4.5, color=RANK[0], label="velocity sample points: min(h, top) − inset")
ax.set_xlim(0, 2); ax.set_ylim(-0.03, 0.16)
ax.set_xlabel("x  (section y = 0.5)"); ax.set_ylabel("z")
ax.set_title("b   Section: the fine LEM surface and the coarse TM top", pad=8)
ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0, -0.2), fontsize=7.8)
ax.text(0.99, 0.97, "inset exaggerated (default 1e-6 × mesh size)", transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=TXT2)

# ---------- feedback panels on one section
h_new = h_fine
h_old = h_new + 0.035 * np.exp(-((xs - 0.95) / 0.12) ** 2) - 0.03 * np.exp(-((xs - 1.55) / 0.12) ** 2)
zmin, zmax = -0.25, 0.20

def frame(ax, title):
    ax.set_xlim(0, 2); ax.set_ylim(zmin, zmax); ax.set_xlabel("x"); ax.set_title(title, pad=6)
    ax.plot(xs, h_old, color=TXT2, lw=1.1, ls="--")
    ax.plot(xs, h_new, color=RANK[1], lw=2)

# (c) StickyAir
ax = fig.add_axes([0.05, 0.07, 0.28, 0.33])
n = 5200
px, pz = rng.uniform(0, 2, n), rng.uniform(zmin, zmax, n)
old_air = pz > np.interp(px, xs, h_old)
above = pz > np.interp(px, xs, h_new)
eroded, deposited = ~old_air & above, old_air & ~above
rock = ~old_air & ~above
ax.plot(px[rock], pz[rock], ".", ms=2.2, color=ROCK)
ax.plot(px[deposited], pz[deposited], ".", ms=3.5, color=SED)
ax.plot(px[eroded], pz[eroded], "o", ms=2.6, mfc="none", mec=TXT, mew=0.6)
frame(ax, "c   StickyAir: swap particle materials")
ax.set_ylabel("z")
ax.plot([], [], ".", ms=7, color=ROCK, label="rock")
ax.plot([], [], ".", ms=7, color=SED, label="air → sediment")
ax.plot([], [], "o", ms=5, mfc="none", mec=TXT, label="rock → air (eroded)")
ax.legend(loc="lower left", fontsize=7.5, ncol=1, frameon=True, framealpha=0.9, edgecolor="none")

# (d) LevelSet on the coarse tectonic nodes
ax = fig.add_axes([0.37, 0.07, 0.28, 0.33])
gx, gz = np.meshgrid(np.arange(0, 2 + 1e-9, 0.125), np.arange(zmin, zmax + 1e-9, 0.05))
phi = gz - np.interp(gx, xs, h_new)
w = 0.03
rho = 0.5 * (1 - np.tanh(phi / w))
cmap = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#bcd7f6", "#257de0", "#123e70"])
cf = ax.contourf(gx, gz, rho, levels=np.linspace(0, 1, 11), cmap=cmap)
ax.contour(gx, gz, phi, levels=[0], colors=[T_LINE], linewidths=1.4)
ax.plot(gx, gz, "+", ms=3, color="#444444", mew=0.5)
frame(ax, "d   LevelSet: φ = z − h on the mesh nodes")
cb = fig.colorbar(cf, ax=ax, orientation="horizontal", fraction=0.05, pad=0.2, ticks=[0, 0.5, 1])
cb.set_label("ρ / ρ_rock = (1 − tanh(φ/w)) / 2", fontsize=8); cb.outline.set_visible(False)

# (e) ALE on the coarse tectonic mesh
ax = fig.add_axes([0.69, 0.07, 0.28, 0.33])
bottom, ncol, nrow = zmin, 9, 7
xa = np.linspace(0, 2, ncol)
s = np.linspace(0, 1, nrow)
top_v = np.interp(xa, xs, h_new)
Z0 = bottom + s[:, None] * (0.0 - bottom) * np.ones(ncol)
Z1 = bottom + s[:, None] * (top_v - bottom)
for Z, col, lw in ((Z0, "#cccccc", 0.8), (Z1, T_LINE, 1.0)):
    for r in range(nrow):
        ax.plot(xa, Z[r], color=col, lw=lw)
    for k in range(ncol):
        ax.plot([xa[k]] * nrow, Z[:, k], color=col, lw=lw)
ax.plot(xa, top_v, "s", ms=4, color=T_LINE)
frame(ax, "e   ALE: top vertices onto h, columns stretched")
ax.text(0.02, 0.19, "grey: mesh as attached (flat top)\nnodes keep s = (z − bottom)/(top − bottom)",
        ha="left", va="top", fontsize=7.5, color=TXT2)

fig.text(0.05, 0.445, "Feedback onto the TM, on the same section (dashed: h before the interval; orange: h after)",
         fontsize=10, weight="bold", color=TXT)
fig.savefig(f"{OUT}/fig3_coupling_resolutions.png")
print("lam", lam, "max |h_fine - h_top|", np.abs(h_fine - h_top).max())
