import matplotlib as mpl
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": "#bdbdbd", "axes.labelcolor": "#444444",
    "xtick.color": "#666666", "ytick.color": "#666666", "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 200, "savefig.facecolor": "white",
    "figure.facecolor": "white", "legend.frameon": False, "legend.fontsize": 8,
})
TXT, TXT2, GRID = "#191919", "#666666", "#d9d9d9"
RANK = ["#257de0", "#f47230", "#00b894"]          # validated all-pairs (first three slots)
T_LINE, S_LINE = "#333333", "#b5b5b5"             # tectonic mesh (coarse), surface mesh (fine)
ROCK, AIR, SED = "#9a9a9a", "#ffffff", "#f2a600"
import os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

def box(ax, x, y, w, h, text, fc="#f4f4f4", ec="#bdbdbd", fs=8.5, weight="normal", color=TXT, lw=1.0, ha="center"):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015",
                                fc=fc, ec=ec, lw=lw))
    tx = x + w / 2 if ha == "center" else x + 0.012
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=color, weight=weight, linespacing=1.35)

def arrow(ax, p, q, color="#555555", lw=1.3, style="-|>", rad=0.0, ms=10, ls="-"):
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls, shrinkA=2, shrinkB=2))
