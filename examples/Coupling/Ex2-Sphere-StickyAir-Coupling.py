# %% [markdown]
# # Coupling 2: a spherical shell with sticky air (uw3 Stokes + uwsp on the sphere)
#
# Here the buoyancy of rock and air comes from the SP surface written onto the
# Stokes mesh (a level set); particles still record rock, air and sediment.
#
# The same coupling as Ex1, on a planet: a buoyant body in the mantle of a
# spherical shell lifts the surface above it; uwsp, running on a separate,
# finer spherical surface mesh (`SphericalManifold`), erodes the continents
# into the sea (sea level is the base level) and deposits sediment; particle
# materials in the Stokes model follow the new surface.
#
# On the sphere "vertical" is radial and "horizontal" is tangential: the SP
# topography is advected along great circles (second-order departure points)
# and lifted by v·r̂. Elevations are heights above the reference radius R0 = 1.
# Run with `mpiexec -n 4 python Ex2-Sphere-StickyAir-Coupling.py`.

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

R0, R_air, R_inner = 1.0, 1.15, 0.55          # surface, top of the sticky air, core-mantle boundary
shell_cell = float(os.environ.get("EX_SHELL_CELL", 0.12))     # Stokes mesh size
sp_cell = float(os.environ.get("EX_SP_CELL", 0.05))           # SP mesh size (finer)
n_steps = int(os.environ.get("EX_STEPS", 6))
every = 1
erodibility = 0.05
deposition_G = 0.5
diffusivity = 2.0e-4
dt_max = 5.0
AIR, ROCK, SEDIMENT = 1, 0, 2

out_dir = "output_coupling_ex2"
if uw.mpi.rank == 0:
    os.makedirs(out_dir, exist_ok=True)

# %% [markdown]
# ## Tectonic model: Stokes in a shell, free slip at both boundaries

# %%
mesh = uw.meshing.SphericalShell(radiusOuter=R_air, radiusInner=R_inner, cellSize=shell_cell)
v = uw.discretisation.MeshVariable("V", mesh, mesh.dim, degree=2)
p = uw.discretisation.MeshVariable("P", mesh, 1, degree=1)

swarm = uw.swarm.Swarm(mesh)
material = swarm.add_variable("material", 1, proxy_degree=1)
swarm.populate(fill_param=3)

x, y, z = mesh.X
r = sympy.sqrt(x**2 + y**2 + z**2)
r_hat = sympy.Matrix([x, y, z]).T / r
blob = sympy.exp(-((x - 0.8) ** 2 + y**2 + (z - 0.1) ** 2) / 0.12**2)   # buoyant body under the continent

# Buoyancy from the SP surface itself (a level set), not from the particles: at this coarse
# resolution the particle proxy in a thin sticky-air layer is noisy enough to drive spurious
# convection. h_T holds the SP height above each node (TectonicSurfaceCoupler.update_surface_field).
h_T = uw.discretisation.MeshVariable("h_T", mesh, 1, degree=1)
interface_width = 0.5 * shell_cell
rock_fraction = 0.5 * (1.0 - sympy.tanh((r - R0 - h_T.sym[0]) / interface_width))
density = rock_fraction - 1.0 * blob
viscosity = sympy.Pow(1.0e-2, 1.0 - rock_fraction)

stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
stokes.constitutive_model.Parameters.shear_viscosity_0 = viscosity
stokes.bodyforce = -density * r_hat                                     # gravity points inwards
Gamma = mesh.Gamma
stokes.add_natural_bc(1.0e4 * Gamma.dot(v.sym) * Gamma, "Upper")       # free slip (penalty)
stokes.add_natural_bc(1.0e4 * Gamma.dot(v.sym) * Gamma, "Lower")
stokes.tolerance = 1.0e-4

# %% [markdown]
# ## Surface-process model: uwsp on a sphere of radius R0
#
# Sea level (h = 0) is the base level: nodes below it are sinks, where the
# rivers drop what they carry. A smooth "continent" plus a little roughness.

# %%
sp_mesh = uw.meshing.SphericalManifold(radius=R0, cellSize=sp_cell)
sp = Quagmire(sp_mesh, downhill_neighbours=2, base_level=0.0)
sx, sy, sz = sp_mesh.X
sr = sympy.sqrt(sx**2 + sy**2 + sz**2)
ex, ey, ez = sx / sr, sy / sr, sz / sr
continent = 0.02 * sympy.exp(-((ex - 0.9) ** 2 + ey**2 + (ez - 0.2) ** 2) / 0.5**2) - 0.004
sp.set_topography(continent + 1.0e-3 * sympy.sin(9.0 * ex + 1.0) * sympy.cos(7.0 * ey + 2.0) * sympy.cos(5.0 * ez))
erosion = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=0.5, n=1.0, d=0.0,
                                         erodibility=erodibility, G=deposition_G, uplift=0.0)
surface = UwspSurface(sp, erosion, diffusivity=diffusivity, geometry="sphere", radius=R0,
                      fixed_boundary=False, base_level=0.0)          # fill_pits="routing"

coupler = TectonicSurfaceCoupler(mesh, v, surface, feedback="sticky_air", every=every,
                                 swarm=swarm, material=material, air_index=AIR, sediment_index=SEDIMENT,
                                 sync_initial=False, zero_net_flux=True)   # see the note below

coupler.update_surface_field(h_T)
points = np.asarray(swarm.coords)
h_p, _ = coupler.surface_height(points)
material.array[:, 0, 0] = np.where(np.linalg.norm(points, axis=1) <= R0 + h_p, ROCK, AIR)

# %% [markdown]
# ## Plotting helpers

# %%
def lonlat(coords):
    e = coords / np.linalg.norm(coords, axis=1)[:, None]
    return np.degrees(np.arctan2(e[:, 1], e[:, 0])), np.degrees(np.arcsin(np.clip(e[:, 2], -1, 1)))


def plot_map(title, filename, values=None, cmap="terrain", label="height above R0", symmetric=False):
    coords, h = surface.gather()
    values = h if values is None else values
    if uw.mpi.rank == 0:
        lon, lat = lonlat(coords)
        fig, ax = plt.subplots(figsize=(9, 4.4))
        lim = np.abs(values).max() if symmetric else None
        im = ax.scatter(lon, lat, c=values, s=6, cmap=cmap, lw=0,
                        vmin=-lim if symmetric else None, vmax=lim if symmetric else None)
        if values is h:
            coast = np.abs(h) < 4.0e-4
            ax.scatter(lon[coast], lat[coast], s=2, c="k", lw=0)
        fig.colorbar(im, ax=ax, label=label)
        ax.set_xlim(-180, 180)
        ax.set_ylim(-90, 90)
        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
        ax.set_title(title)
        fig.savefig(f"{out_dir}/{filename}", dpi=150, bbox_inches="tight")
        plt.close(fig)


def plot_section(title, filename, half_width=0.04):
    pts = np.asarray(swarm.coords)
    mat = np.rint(np.asarray(material.array[:, 0, 0])).astype(int)
    keep = np.abs(pts[:, 2] - 0.1) < half_width
    pts, mat = pts[keep], mat[keep]
    if uw.mpi.size > 1:
        pts = np.vstack(uw.mpi.comm.allgather(pts))
        mat = np.concatenate(uw.mpi.comm.allgather(mat))
    if uw.mpi.rank == 0:
        colours = {ROCK: "#b08850", AIR: "#dbe9f6", SEDIMENT: "#e6c84f"}
        fig, ax = plt.subplots(figsize=(6, 6))
        for m_index, name in ((AIR, "air"), (ROCK, "rock"), (SEDIMENT, "sediment")):
            sel = mat == m_index
            ax.scatter(pts[sel, 0], pts[sel, 1], s=2, color=colours[m_index], label=name, lw=0)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.legend(loc="upper right", markerscale=4, fontsize=8)
        fig.savefig(f"{out_dir}/{filename}", dpi=150, bbox_inches="tight")
        plt.close(fig)


plot_map("Initial SP surface", "ex2_surface_initial.png")
h_start = surface.gather()[1]

# %% [markdown]
# `zero_net_flux=True` removes the area-mean normal velocity at the SP nodes. A material surface over a
# closed, incompressible interior has no net flux, but this coarse Stokes solve (weak mass conservation
# across the sticky-air viscosity jump) has some; without the correction the whole surface rises or sinks.
# The amount removed is printed (`mean_uplift_removed`); it shrinks as the Stokes mesh is refined.

# %% [markdown]
# ## Time loop

# %%
time = 0.0
for step in range(n_steps):
    stokes.solve(zero_init_guess=(step == 0))
    dt = min(0.5 * float(stokes.estimate_dt()), dt_max)
    swarm.advection(v.sym, dt)
    info = coupler.step(dt)
    coupler.update_surface_field(h_T)
    time += dt
    if info.get("coupled"):
        uw.pprint(f"step {step:3d}  t = {time:8.3f}  dt = {dt:7.3f}  mean uplift removed = {info['mean_uplift_removed']:.1e}  "
                  f"max|Δh_SP| = {info['max_abs_dh']:.2e}  eroded = {info['eroded']:.3e}  "
                  f"deposited = {info['deposited']:.3e}  "
                  f"pits filled = {info['filled'] + info['filled_after_move']:.3e}  "
                  f"particles eroded / deposited = {info['particles_eroded']} / {info['particles_deposited']}")

# %% [markdown]
# ## Results

# %%
coords, h_end = surface.gather()
plot_map(f"SP surface after t = {time:.1f}", "ex2_surface_final.png")
plot_map("Change of height (uplift + erosion + deposition)", "ex2_surface_change.png",
         values=h_end - h_start, cmap="RdBu_r", label="Δh", symmetric=True)
plot_section(f"Section z = 0.1 at t = {time:.1f}", "ex2_section.png")

budget = coupler.history
uw.pprint(f"total eroded = {sum(b['eroded'] for b in budget):.4e}, "
          f"deposited = {sum(b['deposited'] for b in budget):.4e}, "
          f"pits filled = {sum(b['filled'] + b['filled_after_move'] for b in budget):.4e}")
