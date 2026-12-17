"""Small coupled set-ups shared by the coupling tests and the parallel-invariance script.

All are collective and deterministic (the meshes are generated the same way on
any number of ranks), so they can be run with ``mpiexec -n N``.
"""

import os
import sys

import numpy as np
import sympy

import underworld3 as uw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from quagmire3 import Quagmire, ErosionDepositionPrecipitation  # noqa: E402
from quagmire3.coupling import UwspSurface, TectonicSurfaceCoupler  # noqa: E402

BOX = (2.0, 1.0)          # SP domain in a box (x, y)
TOP = 0.5                 # flat top of the tectonic box (z)


def gaussian_bump(x, y, x0=0.6, y0=0.5, width=0.15, amplitude=0.1, base=TOP):
    return base + amplitude * sympy.exp(-((x - x0) ** 2 + (y - y0) ** 2) / width**2)


def box_surface(cell=0.04, topography=None, erodibility=0.0, G=0.0, diffusivity=0.0,
                fill_pits=False, max_substep=None):
    """A quagmire3 surface in the box [0, 2] x [0, 1] (absolute heights)."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=BOX, cellSize=cell,
                                             regular=False)
    sp = Quagmire(mesh, downhill_neighbours=2)
    x, y = mesh.X
    sp.set_topography(gaussian_bump(x, y) if topography is None else topography(x, y))
    erosion = None
    if erodibility > 0.0:
        erosion = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=0.5, n=1.0, d=0.0,
                                                 erodibility=erodibility, G=G, uplift=0.0)
    return UwspSurface(sp, erosion, diffusivity=diffusivity, geometry="box",
                       fill_pits=fill_pits, max_substep=max_substep)


def sphere_surface(radius=1.0, cell=0.12, topography=None, erodibility=0.0, G=0.0,
                   base_level=None, fill_pits=False, max_substep=None):
    """A quagmire3 surface on a sphere (heights above ``radius``)."""
    mesh = uw.meshing.SphericalManifold(radius=radius, cellSize=cell)
    sp = Quagmire(mesh, downhill_neighbours=2, base_level=base_level)
    x, y, z = mesh.X
    if topography is None:
        r = sympy.sqrt(x**2 + y**2 + z**2)
        topography = lambda x, y, z: 0.05 * sympy.exp(-((x / r - 1.0) ** 2 + (y / r) ** 2 + (z / r) ** 2) / 0.3**2)
    sp.set_topography(topography(x, y, z))
    erosion = None
    if erodibility > 0.0:
        erosion = ErosionDepositionPrecipitation(sp, precipitation=1.0, m=0.5, n=1.0, d=0.0,
                                                 erodibility=erodibility, G=G, uplift=0.0)
    return UwspSurface(sp, erosion, geometry="sphere", radius=radius, fixed_boundary=False,
                       fill_pits=fill_pits, max_substep=max_substep, base_level=base_level)


def tectonic_box(res=(8, 4, 4), top=TOP):
    """A 3-D box over the SP domain, top at z = ``top``."""
    return uw.meshing.StructuredQuadBox(elementRes=res, minCoords=(0.0, 0.0, 0.0),
                                        maxCoords=(BOX[0], BOX[1], top))


def tectonic_box_sticky_air(res=(8, 4, 6), rock_top=TOP, air_top=0.75, fill_param=2):
    """A 3-D box with rock (0) below ``rock_top`` and air (1) above, on a swarm."""
    mesh = uw.meshing.StructuredQuadBox(elementRes=res, minCoords=(0.0, 0.0, 0.0),
                                        maxCoords=(BOX[0], BOX[1], air_top))
    swarm = uw.swarm.Swarm(mesh)
    material = swarm.add_variable("material", 1, proxy_degree=1)
    swarm.populate(fill_param=fill_param)
    z = np.asarray(swarm.coords)[:, 2]
    material.array[:, 0, 0] = np.where(z <= rock_top, 0.0, 1.0)
    return mesh, swarm, material


def tectonic_shell(radius=1.0, inner=0.6, cell=0.25):
    return uw.meshing.SphericalShell(radiusOuter=radius, radiusInner=inner, cellSize=cell)


def uniform_velocity(v):
    v = np.asarray(v, dtype=float)
    return lambda points: np.tile(v, (np.asarray(points).shape[0], 1))


def rotation_velocity(omega):
    """Solid-body rotation ω × x."""
    omega = np.asarray(omega, dtype=float)
    return lambda points: np.cross(omega, np.asarray(points, dtype=float))


def run_parallel_case(name, steps=3):
    """The configurations compared across rank counts; returns sorted (coords, h)."""
    if name in ("box", "box_flat"):
        # "box": a gently sloping base, so no two nodes tie in height; "box_flat": the bump on a
        # flat base, where filled lakes are flat to round-off and the routing there can differ
        sloping = (lambda x, y: gaussian_bump(x, y) + 0.05 * x + 0.02 * y) if name == "box" else None
        surface = box_surface(cell=0.05, topography=sloping, erodibility=2.0, G=0.5, diffusivity=1.0e-3,
                              fill_pits="surface" if name == "box_flat" else "routing")
        mesh, swarm, material = tectonic_box_sticky_air(res=(6, 3, 4))
        coupler = TectonicSurfaceCoupler(
            mesh, lambda p: np.column_stack((0.05 + 0.0 * p[:, 0], 0.02 * p[:, 0], 0.01 + 0.0 * p[:, 0])),
            surface, feedback="sticky_air", every=2, swarm=swarm, material=material,
            air_index=1, sediment_index=2)
        for _ in range(2 * steps):
            coupler.step(0.2)
        counts = np.array([coupler.history[-1]["particles_eroded"], coupler.history[-1]["particles_deposited"]])
    elif name == "sphere":
        surface = sphere_surface(cell=0.15, erodibility=0.5, G=0.5, base_level=0.0, fill_pits="routing")
        mesh = tectonic_shell(cell=0.3)
        coupler = TectonicSurfaceCoupler(mesh, rotation_velocity((0.0, 0.0, 0.3)), surface,
                                         feedback="ale", every=2)
        for _ in range(2 * steps):
            coupler.step(0.1)
        counts = np.array([0, 0])
    else:
        raise ValueError(name)
    coords, h = surface.gather()
    return coords, h, counts
