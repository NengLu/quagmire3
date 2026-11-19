# %% [markdown]
# # Coupling 1: a 3-D box with sticky air (uw3 Stokes + uwsp)
#
# A buoyant body under a crust pushes the surface up; uwsp erodes the rising
# dome and deposits the sediment around it, and the eroded / deposited material
# is fed back to the Stokes model by changing particle materials (sticky air,
# as in UWGeodynamics–Badlands).
#
# The coupling (`uwsp.coupling.TectonicSurfaceCoupler`), every `every` Stokes steps:
#
# 1. the velocity is sampled at the surface-process (SP) nodes and averaged over the interval;
# 2. the SP surface is advected horizontally (semi-Lagrangian) and lifted by the vertical velocity;
# 3. uwsp erodes, deposits and diffuses it (`ErosionDepositionPrecipitation` + `uw.systems.Diffusion`);
# 4. particles of rock above the new surface become air, air below it becomes sediment.
#
# The SP surface is a separate, finer 2-D mesh in (x, y): it owns the topography.
# All exchanges are parallel (run with `mpiexec -n 4 python Ex1-Box-StickyAir-Coupling.py`).
# Units are non-dimensional.

# %%
import os
import sys

import numpy as np
import sympy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import underworld3 as uw

sys.path.insert(0, "../..")          # the CouplingQuagmire folder that holds uwsp/
from uwsp import Quagmire, ErosionDepositionPrecipitation
from uwsp.coupling import UwspSurface, TectonicSurfaceCoupler

res = tuple(int(n) for n in os.environ.get("EX_RES", "16,8,10").split(","))   # Stokes elements (x, y, z)
sp_cell = 0.03               # SP mesh size (finer than the Stokes mesh: 2 / 16 = 0.125)
n_steps = int(os.environ.get("EX_STEPS", 10))   # Stokes steps
every = 1                    # Stokes steps per coupling interval
erodibility = 0.05           # ε in E = ε P^d (PA)^m S^n (P = 1)
deposition_G = 0.5           # goSPL / Yuan et al. deposition coefficient
diffusivity = 2.0e-4         # hillslope κ
dt_max = 5.0                 # cap on the Stokes step (sticky air is unstable at large steps)
L, W, H, crust_top = 2.0, 1.0, 0.75, 0.5
AIR, ROCK, SEDIMENT = 1, 0, 2

out_dir = "output_coupling_ex1"
if uw.mpi.rank == 0:
    os.makedirs(out_dir, exist_ok=True)

# %% [markdown]
# ## Tectonic model: Stokes in a box, crust under sticky air

# %%
mesh = uw.meshing.StructuredQuadBox(elementRes=res, minCoords=(0.0, 0.0, 0.0), maxCoords=(L, W, H))
v = uw.discretisation.MeshVariable("V", mesh, mesh.dim, degree=2)
p = uw.discretisation.MeshVariable("P", mesh, 1, degree=1)

swarm = uw.swarm.Swarm(mesh)
material = swarm.add_variable("material", 1, proxy_degree=1)
air = swarm.add_variable("air", 1, proxy_degree=1)            # 1 in air: smooth weights for ρ and η
swarm.populate(fill_param=3)

x, y, z = mesh.X
blob = sympy.exp(-((x - 1.0) ** 2 + (y - 0.5) ** 2 + (z - 0.25) ** 2) / 0.12**2)  # buoyant body, held at depth
air_fraction = sympy.Min(1.0, sympy.Max(0.0, air.sym[0]))   # the proxy can overshoot [0, 1]
density = (1.0 - air_fraction) * 1.0 - 1.0 * blob
viscosity = sympy.Pow(1.0e-2, air_fraction)                  # sticky air: 100 times weaker

stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
stokes.constitutive_model.Parameters.shear_viscosity_0 = viscosity
stokes.bodyforce = sympy.Matrix([0.0, 0.0, -density])
stokes.add_dirichlet_bc((0.0, None, None), "Left")
stokes.add_dirichlet_bc((0.0, None, None), "Right")
stokes.add_dirichlet_bc((None, 0.0, None), "Front")
stokes.add_dirichlet_bc((None, 0.0, None), "Back")
stokes.add_dirichlet_bc((None, None, 0.0), "Bottom")
stokes.add_dirichlet_bc((None, None, 0.0), "Top")
stokes.tolerance = 1.0e-4

# %% [markdown]
# ## Surface-process model: uwsp on a finer 2-D mesh
#
# Elevations are absolute z. The boundary of the SP mesh is a fixed base level
# (sediment leaves the domain there). A small partition-independent roughness
# seeds the drainage network.

# %%
sp_mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(L, W), cellSize=sp_cell,
                                            regular=False)
sp = Quagmire(sp_mesh, downhill_neighbours=2)
sx, sy = sp_mesh.X
# a gentle swell that drains to the edges, plus a small roughness
sp.set_topography(crust_top + 0.01 * (1.0 - (sx - 1.0) ** 2 - 4.0 * (sy - 0.5) ** 2)
                  + 2.0e-3 * sympy.sin(17.0 * sx + 3.0) * sympy.cos(13.0 * sy + 1.0))
erosion = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=0.5, n=1.0, d=0.0,
                                         erodibility=erodibility, G=deposition_G, uplift=0.0)
surface = UwspSurface(sp, erosion, diffusivity=diffusivity, geometry="box")   # fill_pits="routing"

coupler = TectonicSurfaceCoupler(mesh, v, surface, feedback="sticky_air", every=every,
                                 swarm=swarm, material=material, air_index=AIR, sediment_index=SEDIMENT,
                                 sync_initial=False, zero_net_flux=True)   # see the note below

# initial materials from the SP surface: rock below it, air above
points = np.asarray(swarm.coords)
h_p, _ = coupler.surface_height(points)
material.array[:, 0, 0] = np.where(points[:, 2] <= h_p, ROCK, AIR)
air.array[:, 0, 0] = (np.asarray(material.array[:, 0, 0]) == AIR).astype(float)

# %% [markdown]
# ## Plotting helpers (rank 0 draws the gathered data)

# %%
def plot_surface(title, filename, field=None, cmap="terrain", label="elevation"):
    coords, h = surface.gather()
    values = h if field is None else field
    if uw.mpi.rank == 0:
        fig, ax = plt.subplots(figsize=(9, 4.2))
        im = ax.tricontourf(coords[:, 0], coords[:, 1], values, levels=40, cmap=cmap)
        fig.colorbar(im, ax=ax, label=label)
        ax.set_aspect("equal")
        ax.set_title(title)
        fig.savefig(f"{out_dir}/{filename}", dpi=150, bbox_inches="tight")
        plt.close(fig)


def plot_section(title, filename, y0=0.5, half_width=0.06):
    pts = np.asarray(swarm.coords)
    mat = np.rint(np.asarray(material.array[:, 0, 0])).astype(int)
    keep = np.abs(pts[:, 1] - y0) < half_width
    pts, mat = pts[keep], mat[keep]
    if uw.mpi.size > 1:
        pts = np.vstack(uw.mpi.comm.allgather(pts))
        mat = np.concatenate(uw.mpi.comm.allgather(mat))
    coords, h = surface.gather()
    line = np.abs(coords[:, 1] - y0) < sp_cell
    if uw.mpi.rank == 0:
        colours = {ROCK: "#b08850", AIR: "#dbe9f6", SEDIMENT: "#e6c84f"}
        fig, ax = plt.subplots(figsize=(9, 3.6))
        for m_index, name in ((AIR, "air"), (ROCK, "rock"), (SEDIMENT, "sediment")):
            sel = mat == m_index
            ax.scatter(pts[sel, 0], pts[sel, 2], s=3, color=colours[m_index], label=name, lw=0)
        order = np.argsort(coords[line, 0])
        ax.plot(coords[line, 0][order], h[line][order], "k-", lw=1, label="SP surface")
        ax.set_xlim(0, L)
        ax.set_ylim(0.3, H)
        ax.set_xlabel("x")
        ax.set_ylabel("z")
        ax.set_title(title)
        ax.legend(loc="upper right", markerscale=4, fontsize=8)
        fig.savefig(f"{out_dir}/{filename}", dpi=150, bbox_inches="tight")
        plt.close(fig)


plot_surface("Initial SP surface", "ex1_surface_initial.png")
h_start = surface.gather()[1]

# %% [markdown]
# `zero_net_flux=True` removes the area-mean normal velocity at the SP nodes. A material surface over a
# closed, incompressible interior has no net flux, but this coarse Stokes solve (weak mass conservation
# across the sticky-air viscosity jump) has some; without the correction the whole surface rises or sinks.
# The amount removed is printed (`mean_uplift_removed`); it shrinks as the Stokes mesh is refined.

# %% [markdown]
# ## Time loop: Stokes, particle advection, coupling

# %%
time = 0.0
for step in range(n_steps):
    stokes.solve(zero_init_guess=(step == 0))
    dt = min(0.5 * float(stokes.estimate_dt()), dt_max)
    swarm.advection(v.sym, dt)
    info = coupler.step(dt)
    air.array[:, 0, 0] = (np.rint(np.asarray(material.array[:, 0, 0])) == AIR).astype(float)
    time += dt
    if info.get("coupled"):
        uw.pprint(f"step {step:3d}  t = {time:8.3f}  dt = {dt:7.3f}  mean uplift removed = {info['mean_uplift_removed']:.1e}  "
                  f"max|Δh_SP| = {info['max_abs_dh']:.2e}  eroded = {info['eroded']:.3e}  "
                  f"deposited = {info['deposited']:.3e}  pits filled = {info['filled'] + info['filled_after_move']:.3e}  "
                  f"particles eroded / deposited = "
                  f"{info['particles_eroded']} / {info['particles_deposited']}")

# %% [markdown]
# ## Results

# %%
coords, h_end = surface.gather()
plot_surface(f"SP surface after t = {time:.1f}", "ex1_surface_final.png")
plot_surface("Change of elevation (uplift + erosion + deposition)", "ex1_surface_change.png",
             field=h_end - h_start, cmap="RdBu_r", label="Δh")
erosion_rate = np.asarray(sp._graph_values(erosion.erosion_rate))[surface.owned]
if uw.mpi.size > 1:
    erosion_rate = np.concatenate(uw.mpi.comm.allgather(erosion_rate))
    owned = np.vstack(uw.mpi.comm.allgather(np.asarray(sp.coords)[surface.owned]))
else:
    owned = np.asarray(sp.coords)[surface.owned]
order = np.lexsort(np.round(owned, 9).T[::-1])
plot_surface("Erosion rate (last interval)", "ex1_erosion_rate.png", field=erosion_rate[order],
             cmap="magma", label="E")
plot_section(f"Section y = 0.5 at t = {time:.1f}", "ex1_section.png")

budget = coupler.history
uw.pprint(f"total eroded = {sum(b['eroded'] for b in budget):.4e}, "
          f"deposited = {sum(b['deposited'] for b in budget):.4e}, "
          f"pits filled = {sum(b['filled'] + b['filled_after_move'] for b in budget):.4e}, "
          f"SP volume change by surface processes = {sum(b['volume_change'] for b in budget):.4e}")
