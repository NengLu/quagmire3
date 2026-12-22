"""
quagmire3 surface-process scaling test on a spherical manifold — Ex10 workload.

A made-up planet (the Ex10 topography) on a closed sphere with a sea level, run through the
whole quagmire3 workflow: flow routing, upstream integrals, pit filling and a few landscape-
evolution steps. Times each part as a PETSc log stage so weak and strong scaling can be read
per operation.

Two meshes (``-uw_mesh``):
  manifold — uw.meshing.SphericalManifold (Ex11 case)
  shell    — the outer surface of uw.meshing.SphericalShell via mesh.extract_surface (Ex12 case)

Resolution: cellSize = 1 / uw_res (chord length on the unit sphere), so the node count grows
as uw_res^2. For WEAK scaling the work per rank is constant when ranks grow as uw_res^2: use
the launcher with UW_DIM=2 (NTASKS = i^2, UW_RESOLUTION = SCALING_BASE * i).

PETSc log stages:
  mesh_setup        — mesh creation (gmsh; cached .msh reused on later runs) and distribution
  quagmire_setup    — Quagmire(): node graph on the overlapped DM, nodal areas, RBF weights,
                      slope projection solver
  first_routing     — first set_topography: downhill matrices, upstream area (cumulative flow),
                      slope projection (includes JIT compilation)
  steady_routing    — set_topography again with the same surface (JIT-warm hot path)
  upstream_integral — upstream integral of a rainfall expression (sympy evaluate + cascade)
  pit_fill          — local patch fill then swamp fill until no land pits are left
  landscape_steps   — uw_nsteps steps of stream-power incision + hillslope diffusion

The cascade (cumulative flow) is an iteration whose count equals the longest flow path in
matrix hops, so it GROWS with resolution (~ uw_res) even at fixed work per rank. Its iteration
count is recorded in run_info.json; time per cascade iteration is the number that should stay
flat under weak scaling.

Usage:
  mpiexec -n $NTASKS python quagmire-scaling.py -uw_scaling Weak -uw_res 32 -uw_job 1 -uw_idx 1
  (the -uw_tol / -uw_maxits / ... options the scaling launcher passes are accepted and ignored)
"""

import os
import sys
import json

import numpy as np
import sympy
from petsc4py import PETSc

import underworld3 as uw

uw.timing.start()

sys.path.insert(0, os.environ.get("QUAGMIRE3_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")))
from quagmire3 import Quagmire, ErosionDeposition  # noqa: E402

# --------------------------------------------------------------------------- #
# Parameters (CLI: -uw_name value)                                             #
# --------------------------------------------------------------------------- #
params = uw.Params(
    uw_scaling    = "none",
    uw_res        = 16,          # cellSize = 1 / uw_res on the unit sphere
    uw_mesh       = "manifold",  # manifold | shell
    uw_neighbours = 2,           # downhill_neighbours
    uw_nsteps     = 5,           # landscape-evolution steps
    uw_job        = 0,
    uw_idx        = 0,
    # passed by the underworld3-scaling launcher; not used here
    uw_tol        = 0.0,
    uw_maxits     = 0,
)
params.summary("quagmire-scaling parameters")

scaling, res, mesh_type = params.uw_scaling, params.uw_res, params.uw_mesh
job, it = params.uw_job, params.uw_idx
sea_level = 0.0

output_base = os.environ.get("OUTPUT_BASE", "scaling_runs")
dir_name = os.environ.get("NAME", "out")
output_dir = f"{output_base}/{dir_name}/quagmire_out/{scaling}_{mesh_type}_res{res}_job{job}_iter{it}"
if uw.mpi.rank == 0:
    os.makedirs(output_dir, exist_ok=True)
    uw.pprint(f"output: {output_dir}")


def planet(xyz):
    """Ex10's made-up planet: smooth continents plus closed basins on land."""
    rng = np.random.default_rng(42)                 # same basins on every rank
    centres = rng.normal(size=(40, 3))
    centres /= np.linalg.norm(centres, axis=1)[:, None]
    x, y, z = xyz.T
    continents = (0.35 * z + 0.45 * x * y + 0.30 * np.sin(3.0 * x) * np.cos(2.0 * z)
                  + 0.20 * y + 0.15 * np.cos(4.0 * y + 1.0) * x)
    chord2 = ((xyz[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
    basins = -0.15 * np.exp(-chord2 / 0.1**2).sum(axis=1)
    return continents + basins * (continents > 0.1)


def stage(name):
    s = PETSc.Log.Stage(name)
    s.push()
    return s


# --------------------------------------------------------------------------- #
# STAGE: mesh_setup                                                            #
# --------------------------------------------------------------------------- #
s = stage("mesh_setup")
if mesh_type == "manifold":
    mesh = uw.meshing.SphericalManifold(radius=1.0, cellSize=1.0 / res)
elif mesh_type == "shell":
    shell = uw.meshing.SphericalShell(radiusOuter=1.0, radiusInner=0.55, cellSize=1.0 / res)
    mesh = shell.extract_surface("Upper")
else:
    raise ValueError(f"uw_mesh must be 'manifold' or 'shell', got {mesh_type!r}")
s.pop()

# --------------------------------------------------------------------------- #
# STAGE: quagmire_setup                                                        #
# --------------------------------------------------------------------------- #
s = stage("quagmire_setup")
sp = Quagmire(mesh, downhill_neighbours=params.uw_neighbours, base_level=sea_level)
height = planet(np.asarray(sp.topography.coords))
s.pop()

n_nodes = sp.gvec.getSize()
uw.pprint(f"{mesh_type}: {n_nodes} nodes on {uw.mpi.size} ranks ({n_nodes / uw.mpi.size:.0f} per rank)")

# --------------------------------------------------------------------------- #
# STAGE: first_routing / steady_routing                                        #
# --------------------------------------------------------------------------- #
s = stage("first_routing")
sp.set_topography(height)
s.pop()

s = stage("steady_routing")
sp.set_topography(height)
s.pop()
_, cascade_its = sp.cumulative_flow(sp.area, return_iterations=True)
land_pits_initial = sp.identify_global_low_points(ref_height=sea_level)

# --------------------------------------------------------------------------- #
# STAGE: upstream_integral                                                     #
# --------------------------------------------------------------------------- #
s = stage("upstream_integral")
Q = sp.upstream_integral(1.0 + sp.topography.sym[0] ** 2, name="Q_rain")
s.pop()

# --------------------------------------------------------------------------- #
# STAGE: pit_fill                                                              #
# --------------------------------------------------------------------------- #
s = stage("pit_fill")
sp.low_points_local_patch_fill(its=2, smoothing_steps=1, fraction=0.5, ref_height=sea_level)
swamp_passes = 0
for swamp_passes in range(1, 101):
    if sp.identify_global_low_points(ref_height=sea_level) == 0:
        break
    sp.low_points_swamp_fill(ref_height=sea_level)
s.pop()
land_pits_final = sp.identify_global_low_points(ref_height=sea_level)

# --------------------------------------------------------------------------- #
# STAGE: landscape_steps                                                       #
# --------------------------------------------------------------------------- #
s = stage("landscape_steps")
hillslope = uw.systems.Diffusion(mesh, sp.topography, theta=0.5)
hillslope.constitutive_model = uw.constitutive_models.DiffusionModel
hillslope.constitutive_model.Parameters.diffusivity = 1.0e-4
transport = ErosionDeposition(sp, rainfall=1.0, m=0.5, n=1.0, efficiency=0.05)
for step in range(params.uw_nsteps):
    dt = transport.estimate_dt()
    transport.update_rates()
    sp.set_topography(np.array(sp.topography.array[:, 0, 0]) - dt * transport.erosion_rate.array[:, 0, 0])
    sp.diffuse(hillslope, dt)
s.pop()

# --------------------------------------------------------------------------- #
# Run metadata and timing                                                      #
# --------------------------------------------------------------------------- #
nodes_per_rank = uw.mpi.comm.allgather(len(sp._owned))
if uw.mpi.rank == 0:
    with open(f"{output_dir}/run_info.json", "w") as fp:
        json.dump({
            "model": "quagmire-scaling",
            "mesh": mesh_type,
            "res": res,
            "nprocs": uw.mpi.size,
            "scaling": scaling,
            "n_nodes": int(n_nodes),
            "owned_nodes_per_rank": {"min": int(min(nodes_per_rank)), "max": int(max(nodes_per_rank))},
            "downhill_neighbours": params.uw_neighbours,
            "cascade_iterations": int(cascade_its),
            "land_pits_initial": int(land_pits_initial),
            "land_pits_final": int(land_pits_final),
            "swamp_passes": int(swamp_passes),
            "nsteps": params.uw_nsteps,
        }, fp, indent=4)

uw.mpi.barrier()
# CSV only: the ASCII table path of print_table is slow (can hang) in parallel
uw.timing.print_table(filename=f"{output_dir}/timing.csv")
uw.pprint(f"Timing written to {output_dir}/timing.csv")
