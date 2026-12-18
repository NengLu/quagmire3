"""Fig 1: what talks to what in underworld3.coupling.surface."""
import matplotlib.pyplot as plt
from style import *

fig = plt.figure(figsize=(13, 7.0))
ax = fig.add_axes([0.01, 0.01, 0.98, 0.93])
ax.set_xlim(0, 1); ax.set_ylim(0, 0.93); ax.axis("off")
fig.text(0.012, 0.955, "How underworld3 couples a tectonic model (TM) to a landscape evolution model (LEM)",
         fontsize=13, weight="bold", color=TXT)
fig.text(0.012, 0.925, "underworld3.coupling.surface (branch feature/surface-coupling) — Coupler-TMnLEM is SurfaceCoupler in the code, LEM is SurfaceModel; quagmire3 is the \"uwsp\" backend",
         fontsize=9, color=TXT2)

# --- columns
ax.text(0.02, 0.885, "TECTONIC MODEL, TM  (underworld3)", fontsize=9, weight="bold", color=TXT2)
ax.text(0.375, 0.885, "Coupler-TMnLEM", fontsize=9, weight="bold", color=TXT2)
ax.text(0.70, 0.885, "LEM  (SurfaceModel protocol)", fontsize=9, weight="bold", color=TXT2)

box(ax, 0.02, 0.69, 0.265, 0.17,
    "Stokes solve on the tectonic mesh\n(box 3-D, 2-D (x, z), or spherical shell)\n\nvelocity v: MeshVariable, sympy\nexpression or callable",
    fc="#eef4fc", ec="#9cc2ee")
box(ax, 0.02, 0.50, 0.265, 0.15,
    "TM state the LEM acts on\n• swarm material index (particles)\n• a scalar MeshVariable (level set)\n• mesh node positions (ALE)",
    fc="#eef4fc", ec="#9cc2ee")

box(ax, 0.36, 0.55, 0.275, 0.31,
    "coupler.step(dt)   — after every tectonic step\n\n"
    "1  sample v just under the LEM nodes\n"
    "    (global_evaluate, inset below min(h, mesh top))\n"
    "2  accumulate displacement  D += v·dt\n"
    "3  every N steps:  v̄ = D / Δt\n"
    "      LEM.move(v̄_h, v̄·n, Δt)\n"
    "      Δh_SP = LEM.erode(Δt)\n"
    "4  update_feedback()  → TM\n\n"
    "optional: zero_net_flux, sync_initial",
    fc="#fafafa", ec="#8c8c8c", ha="left", fs=8.4)

box(ax, 0.705, 0.69, 0.28, 0.17,
    "SurfaceProcess(backend, surface, rivers, hillslope)\n\nsurface: BoxSurface · SphereSurface · StripSurface\nrivers: StreamPower  E = K Pᵈ Qᵐ Sⁿ, deposition G\nhillslope: HillslopeDiffusion  ∂h/∂t = κ∇²h",
    fc="#fff4ec", ec="#f7b58f", fs=8.2)
box(ax, 0.705, 0.50, 0.28, 0.15,
    "LEM (SurfaceModel): owns the topography h\n• move(v_h, uplift, dt): semi-Lagrangian, 2nd-order\n   departure points, + uplift; base level fixed\n• erode(dt) → Δh_SP and a volume budget\n• elevation_at(points) via SurfaceInterpolator",
    fc="#fff4ec", ec="#f7b58f", ha="left", fs=8.2)

# arrows between columns
arrow(ax, (0.293, 0.775), (0.352, 0.775), color=RANK[0], lw=2)
ax.text(0.322, 0.79, "v", ha="center", fontsize=9, color=TXT, weight="bold")
arrow(ax, (0.643, 0.76), (0.697, 0.76), color=RANK[0], lw=2)
ax.text(0.67, 0.775, "v̄_h, v̄·n", ha="center", fontsize=8.5, color=TXT)
arrow(ax, (0.697, 0.575), (0.643, 0.575), color=RANK[1], lw=2)
ax.text(0.67, 0.59, "h", ha="center", fontsize=8.5, color=TXT)
arrow(ax, (0.352, 0.575), (0.293, 0.575), color=RANK[1], lw=2)
ax.text(0.322, 0.59, "h", ha="center", fontsize=9, color=TXT, weight="bold")

# --- feedback strategies
ax.text(0.02, 0.445, "FEEDBACK STRATEGIES  (how the TM receives h)", fontsize=9, weight="bold", color=TXT2)
fb = [("StickyAir(swarm, material, air, sediment)", "rock above h → air (erosion)\nair below h → sediment (deposition)\nmesh fixed; as UWGeodynamics"),
      ("LevelSet(variable, signed=False)", "writes h, or φ = z − h (r − R − h),\nonto mesh nodes: smooth density\nρ = ρ_rock(1 − tanh(φ/w))/2"),
      ("ALE(bottom=None)", "top vertices moved onto h; nodes keep\ntheir height fraction s; mesh.deform\nfollows the flow every step"),
      ("FreeSurface", "not available yet: uw3 has no public\nway to add Δh_SP between\nFreeSurface.advance() calls")]
for i, (title, body) in enumerate(fb):
    x = 0.02 + i * 0.245
    na = title == "FreeSurface"
    box(ax, x, 0.305, 0.225, 0.12, "", fc="#f7f7f7" if na else "#f2f8f2", ec="#cfcfcf" if na else "#9fd3a8")
    ax.text(x + 0.012, 0.405, title, fontsize=8.4, weight="bold", color=TXT2 if na else TXT, va="center")
    ax.text(x + 0.012, 0.355, body, fontsize=8, color=TXT2 if na else TXT, va="center", linespacing=1.3)
arrow(ax, (0.4975, 0.55), (0.4975, 0.43), color="#555555", lw=1.3)

# --- placements / backends
ax.text(0.02, 0.255, "BACKENDS AND WHERE THEY RUN  (placement)", fontsize=9, weight="bold", color=TXT2)
pl = [("distributed", "uwsp  (quagmire3)", "MeshSurface: the LEM on an underworld3 mesh\n(UnstructuredSimplexBox / SphericalManifold),\npartitioned by uw3 over all ranks; ghosts via\nlocalToGlobal / globalToLocal"),
      ("distributed", "gospl", "goSPL partitions its own DMPlex (ParMETIS)\nover COMM_WORLD: every rank runs a piece"),
      ("root", "fastscape · landlab", "RootSurface: serial engine on rank 0; rank 0\nowns every LEM node, all transfer queries\nare sent to rank 0"),
      ("remote", "any engine, other Python", "EngineClient on rank 0 ↔ bridge.py serve\n(Unix socket / 127.0.0.1, HMAC key, JSON +\nraw array frames, no pickle)")]
for i, (kind, name, body) in enumerate(pl):
    x = 0.02 + i * 0.245
    box(ax, x, 0.04, 0.225, 0.19, "", fc="#fafafa", ec="#cfcfcf")
    ax.text(x + 0.012, 0.205, kind, fontsize=7.8, color=TXT2, va="center", style="italic")
    ax.text(x + 0.012, 0.177, name, fontsize=9, weight="bold", color=TXT, va="center")
    ax.text(x + 0.012, 0.10, body, fontsize=7.8, color=TXT, va="center", linespacing=1.3)

fig.savefig(f"{OUT}/fig1_coupling_architecture.png")
print("ok")
