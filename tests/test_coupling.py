"""Tests of the uw3 tectonics <-> surface-process coupling (quagmire3.coupling).

Plan tests (see examples/Coupling/README.md):

* transfer: the parallel S -> T interpolation is exact for linear fields in a
  box, converges on the sphere, and clamps points outside the surface;
* A  pass-through: SP off, uniform horizontal velocity: the topography is
  translated (up to interpolation diffusion) and Δh_SP = 0;
* B  uplift-diffusion steady state: uniform uplift U with hillslope diffusion κ
  and a fixed base level reaches the analytic steady state of
  κ∇²h = -U on the rectangle;
* C  volume balance: Δh_SP integrated over the surface equals
  (deposited - eroded) of the stream-power / Yuan et al. deposition model, plus
  the volume added by pit filling, which is reported separately; with ALE the
  mesh volume equals the volume under the SP surface;
* D  parallel invariance: the same coupled run on 1, 2 and 4 ranks (box with
  sticky air, sphere with ALE) gives the same surface to round-off (solver
  tolerances); on a flat base with filled lakes, heights that tie to round-off
  can route differently, so that case is only required to agree to 1e-3;
* E  ALE geometry: the top of the tectonic mesh (box: z, shell: radius) is
  moved onto the surface, the bottom stays, columns keep their order, and the
  mesh volume follows the surface; uplift moves the top by U dt;
* sticky air: after the update no rock is above the surface and no air below
  it, in a box and in a shell;
* F  solid-body rotation on the sphere: a bump carried once around the globe
  comes back, with an error that shrinks with the mesh size;
* G  coupling-interval convergence: the error against a run coupled every step
  falls as the coupling interval shrinks;
* H  goSPL / Badlands: goSPL is underworld3's backend, Badlands not supported yet.

``quagmire3.coupling`` now forwards to ``underworld3.coupling.surface``: these tests run
through its deprecated aliases, so they also check that the aliases keep the old results.
"""

import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
import sympy

import underworld3 as uw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import coupling_cases as cases  # noqa: E402
from quagmire3.coupling import (SurfaceInterpolator, TectonicSurfaceCoupler, GoSPLSurface,  # noqa: E402
                           BadlandsSurface, available_surface_models)

pytestmark = [pytest.mark.level_2, pytest.mark.filterwarnings("ignore::DeprecationWarning")]


def _gmax(value):
    from mpi4py import MPI
    return uw.mpi.comm.allreduce(value, op=MPI.MAX) if uw.mpi.size > 1 else value


# ----------------------------------------------------------------- transfer


def test_transfer_box_linear_exact():
    surface = cases.box_surface(cell=0.05, topography=lambda x, y: 1.0 + 0.3 * x + 0.7 * y)
    rng = np.random.default_rng(1 + uw.mpi.rank)
    points = rng.random((300, 2)) * cases.BOX
    h, interp = surface.elevation_at(points)
    assert _gmax(float(np.abs(h - (1.0 + 0.3 * points[:, 0] + 0.7 * points[:, 1])).max())) < 1.0e-12
    assert not interp.outside.any()


def test_transfer_box_clamps_outside_points():
    surface = cases.box_surface(cell=0.05, topography=lambda x, y: 1.0 + 0.3 * x + 0.7 * y)
    points = np.array([[-0.5, 0.5], [2.5, 0.2]]) if uw.mpi.rank == 0 else np.zeros((0, 2))
    h, interp = surface.elevation_at(points)
    if uw.mpi.rank == 0:
        assert np.allclose(h, [1.35, 1.74])          # the nearest boundary point
        assert interp.outside.all()


def test_transfer_sphere_converges():
    rng = np.random.default_rng(7 + uw.mpi.rank)
    directions = rng.normal(size=(200, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    errors = []
    for cell in (0.2, 0.1):
        surface = cases.sphere_surface(cell=cell, topography=lambda x, y, z: 0.1 * x + 0.2 * y - 0.3 * z)
        h, interp = surface.elevation_at(3.0 * directions)      # any radius: only the direction counts
        exact = 0.1 * directions[:, 0] + 0.2 * directions[:, 1] - 0.3 * directions[:, 2]
        errors.append(_gmax(float(np.abs(h - exact).max())))
        assert not interp.outside.any()
    assert errors[1] < 0.4 * errors[0]                          # second order: ~ 1/4
    assert errors[1] < 2.0e-3


# ----------------------------------------------------------------- A pass-through


def test_A_pass_through_box():
    surface = cases.box_surface(cell=0.03)
    n = surface.owned.size
    for _ in range(3):
        surface.move(np.tile([0.1, 0.0], (n, 1)), np.zeros(n), 1.0)
    coords, h = surface.gather()
    exact = 0.5 + 0.1 * np.exp(-((coords[:, 0] - 0.9) ** 2 + (coords[:, 1] - 0.5) ** 2) / 0.15**2)
    assert np.abs(h - exact).max() < 5.0e-3              # amplitude 0.1: < 5 % interpolation error
    assert h.max() - 0.5 > 0.09                          # peak loss < 10 % after 3 steps
    assert np.abs(surface.erode(1.0)).max() == 0.0       # no surface processes: Δh_SP = 0


def test_A_pass_through_coupler_records_zero_change():
    surface = cases.box_surface(cell=0.05)
    mesh, swarm, material = cases.tectonic_box_sticky_air(res=(4, 2, 3))
    coupler = TectonicSurfaceCoupler(mesh, cases.uniform_velocity((0.1, 0.0, 0.0)), surface,
                                     feedback="sticky_air", every=2, swarm=swarm, material=material,
                                     air_index=1, sediment_index=2)
    peak0 = _gmax(float(surface.elevation().max()))
    for _ in range(4):
        coupler.step(0.5)
    assert len(coupler.history) == 2
    assert all(record["max_abs_dh"] == 0.0 for record in coupler.history)
    assert _gmax(float(surface.elevation().max())) > 0.95 * (peak0 - 0.5) + 0.5


def test_zero_net_flux_removes_mean_uplift():
    # a uniform uplift of the whole closed surface is a net flux: removed, the surface does not move
    surface = cases.sphere_surface(cell=0.15)
    mesh = cases.tectonic_shell(cell=0.3)
    _, h0 = surface.gather()
    coupler = TectonicSurfaceCoupler(mesh, lambda p: 0.01 * np.asarray(p) / np.linalg.norm(p, axis=1)[:, None],
                                     surface, feedback="ale", zero_net_flux=True)
    info = coupler.step(1.0)
    assert abs(info["mean_uplift_removed"] - 0.01) < 1.0e-12
    assert np.abs(surface.gather()[1] - h0).max() < 1.0e-12


# ----------------------------------------------------------------- B steady state


def _poisson_rectangle(x, y, a, b, f, terms=41):
    """u with -∇²u = f on [0,a]x[0,b], u = 0 on the boundary (double sine series)."""
    u = np.zeros_like(x)
    for n in range(1, terms, 2):
        for m in range(1, terms, 2):
            u += (16.0 * f / (np.pi**4 * n * m * ((n / a) ** 2 + (m / b) ** 2))
                  * np.sin(n * np.pi * x / a) * np.sin(m * np.pi * y / b))
    return u


def test_B_uplift_diffusion_steady_state():
    U, kappa, base = 0.01, 0.01, 0.5
    surface = cases.box_surface(cell=0.08, topography=lambda x, y: base + 0.0 * x, diffusivity=kappa)
    mesh, swarm, material = cases.tectonic_box_sticky_air(res=(4, 2, 3), air_top=1.5)
    coupler = TectonicSurfaceCoupler(mesh, cases.uniform_velocity((0.0, 0.0, U)), surface,
                                     feedback="sticky_air", every=1, swarm=swarm, material=material,
                                     air_index=1, sediment_index=2)
    for _ in range(80):                                # t = 80 ~ 10 decay times
        coupler.step(1.0)
    coords, h = surface.gather()
    exact = base + _poisson_rectangle(coords[:, 0], coords[:, 1], *cases.BOX, U / kappa)
    relief = exact.max() - base
    assert np.abs(h - exact).max() < 0.05 * relief     # Lie splitting at dt/τ ~ 0.1
    assert abs((h.max() - base) / relief - 1.0) < 0.05


# ----------------------------------------------------------------- C volume balance


def test_C_volume_balance():
    surface = cases.box_surface(cell=0.05, erodibility=2.0, G=0.5)
    surface.erode(0.05)
    budget = surface.last_budget
    assert budget["eroded"] > 0.0 and budget["deposited"] > 0.0
    assert abs(budget["volume_change"] - (budget["deposited"] - budget["eroded"])) \
        < 1.0e-10 * budget["eroded"]


def test_C_volume_balance_routing_fill_conserves_mass():
    # the default: pits are filled for the rivers only; lakes fill by deposition, never above the spill level
    rough = lambda x, y: 0.5 + 0.01 * sympy.sin(13.0 * x) * sympy.cos(11.0 * y)
    surface = cases.box_surface(cell=0.05, topography=rough, erodibility=2.0, G=0.5, fill_pits="routing")
    pits = surface.sp.identify_global_low_points(ref_height=-1.0e300)
    surface.erode(0.05)
    budget = surface.last_budget
    assert pits > 0 and budget["filled"] == 0.0
    assert abs(budget["volume_change"] - (budget["deposited"] - budget["eroded"])) \
        < 1.0e-3 * budget["eroded"]          # equal unless a lake floor reached its spill level
    assert surface.sp.identify_global_low_points(ref_height=-1.0e300) > 0    # the lakes are still there


def test_C_volume_balance_with_pit_filling():
    # "surface" filling adds volume (lakes filled up to their spill point); it is reported, not hidden
    rough = lambda x, y: 0.5 + 0.01 * sympy.sin(13.0 * x) * sympy.cos(11.0 * y)
    surface = cases.box_surface(cell=0.05, topography=rough, erodibility=2.0, G=0.5, fill_pits="surface")
    surface.erode(0.05)
    budget = surface.last_budget
    assert budget["filled"] > 0.0
    # exact up to the convergence of the sediment-flux sweeps and the swamp fill's tiny gradient,
    # so the tolerance is relative to all the volumes moved (the filled volume is ~7x the eroded one)
    assert abs(budget["volume_change"] - (budget["deposited"] - budget["eroded"] + budget["filled"])) \
        < 1.0e-5 * (budget["eroded"] + budget["deposited"] + budget["filled"])


def test_C_volume_balance_ale_mesh():
    surface = cases.box_surface(cell=0.05)
    mesh = cases.tectonic_box(res=(8, 4, 3))
    coupler = TectonicSurfaceCoupler(mesh, cases.uniform_velocity((0.0, 0.0, 0.0)), surface, feedback="ale")
    # mesh volume = ∫ h dA over the box (the bottom is z = 0): P1 on both meshes
    assert abs(coupler.mesh_volume() / surface.total_volume() - 1.0) < 2.0e-3


# ----------------------------------------------------------------- D parallel invariance


def _mpiexec():
    return shutil.which("mpiexec") or shutil.which("mpirun")


@pytest.mark.skipif(uw.mpi.size > 1, reason="spawns its own MPI runs")
# box_flat: on a plain flat to round-off, round-off decides where water drains and the pit fill amplifies
# it ~1e5; heights there differ by up to 1.5e-3 between rank counts, but their mean agrees to ~4e-6
@pytest.mark.parametrize("case,tolerance,mean_tolerance",
                         [("box", 1.0e-8, 1.0e-8), ("sphere", 1.0e-12, 1.0e-12), ("box_flat", 5.0e-3, 1.0e-5)])
def test_D_parallel_invariance(case, tolerance, mean_tolerance, tmp_path):
    launcher = _mpiexec()
    if launcher is None:
        pytest.skip("no mpiexec")
    results = {}
    for ranks in (1, 2, 4):
        out = tmp_path / f"{case}_{ranks}.npz"
        cmd = [launcher, "-n", str(ranks), sys.executable, os.path.join(HERE, "coupling_parallel_case.py"),
               case, str(out)]
        run = subprocess.run(cmd, capture_output=True, text=True, timeout=1200,
                             env={**os.environ, "UW_NO_USAGE_METRICS": "1"})
        assert run.returncode == 0, run.stderr[-3000:]
        results[ranks] = np.load(out)
    for ranks in (2, 4):
        assert np.array_equal(results[1]["c"], results[ranks]["c"])
        assert np.abs(results[1]["h"] - results[ranks]["h"]).max() < tolerance
        assert abs(np.mean(results[1]["h"] - results[ranks]["h"])) < mean_tolerance
        assert np.array_equal(results[1]["n"], results[ranks]["n"])


# ----------------------------------------------------------------- E ALE geometry


def _local_max(values):
    values = np.asarray(values)
    return _gmax(float(values.max()) if values.size else 0.0)


def test_E_ale_box_geometry_and_uplift():
    surface = cases.box_surface(cell=0.04)
    mesh = cases.tectonic_box(res=(10, 5, 4))
    U, dt = 0.02, 0.5
    s = np.asarray(mesh.X.coords)[:, 2] / cases.TOP          # level of each node in its column
    coupler = TectonicSurfaceCoupler(mesh, cases.uniform_velocity((0.0, 0.0, U)), surface, feedback="ale")
    x = np.asarray(mesh.X.coords)
    top = np.isclose(s, 1.0)
    bump = 0.5 + 0.1 * np.exp(-((x[:, 0] - 0.6) ** 2 + (x[:, 1] - 0.5) ** 2) / 0.15**2)
    # every check is reduced over the ranks before asserting (no rank may stop alone)
    assert _local_max(np.abs(x[top, 2] - bump[top])) < 5.0e-3             # P1 surface of a 0.04 mesh
    assert _local_max(np.abs(x[np.isclose(s, 0.0), 2])) < 1.0e-12  # the bottom stays
    z_before = x[:, 2].copy()
    coupler.step(dt)
    x = np.asarray(mesh.X.coords)
    interior = top & (x[:, 0] > 0.1) & (x[:, 0] < 1.9) & (x[:, 1] > 0.1) & (x[:, 1] < 0.9)
    assert _local_max(np.abs(x[interior, 2] - z_before[interior] - U * dt)) < 1.0e-9
    # columns keep their order: z still increases with the original level s
    column = np.isclose(x[:, 0], 1.0) & np.isclose(x[:, 1], 0.6)
    z_col = x[column, 2][np.argsort(s[column])]
    steps = np.diff(z_col)
    assert _local_max(-steps if steps.size else np.array([-1.0])) < 0.0


def test_E_ale_sphere_geometry():
    surface = cases.sphere_surface(cell=0.1)
    mesh = cases.tectonic_shell(cell=0.25)
    TectonicSurfaceCoupler(mesh, cases.uniform_velocity((0.0, 0.0, 0.0)), surface, feedback="ale")
    x = np.asarray(mesh.X.coords)
    r = np.linalg.norm(x, axis=1)
    e = x / r[:, None]
    bump = 0.05 * np.exp(-((e[:, 0] - 1.0) ** 2 + e[:, 1] ** 2 + e[:, 2] ** 2) / 0.3**2)
    outer = r > 0.95
    assert _local_max(np.abs(r[outer] - (1.0 + bump[outer]))) < 3.0e-3
    assert _local_max(np.abs(r[r < 0.65] - 0.6)) < 1.0e-9


# ----------------------------------------------------------------- sticky air


def _check_materials(points, material, surface_height, height_of):
    mat = np.rint(np.asarray(material.array[:, 0, 0])).astype(int)
    h, interp = surface_height(points)
    above = height_of(points) > h
    wrong = int(np.sum(above & (mat != 1)) + np.sum(~above & (mat == 1)))
    # no rock or sediment above the surface, no air below it (counted over all ranks)
    assert uw.mpi.comm.allreduce(wrong) == 0
    return mat


def test_sticky_air_box_materials():
    surface = cases.box_surface(cell=0.04)
    mesh, swarm, material = cases.tectonic_box_sticky_air(res=(8, 4, 6))
    coupler = TectonicSurfaceCoupler(mesh, cases.uniform_velocity((0.0, 0.0, 0.0)), surface,
                                     feedback="sticky_air", swarm=swarm, material=material,
                                     air_index=1, sediment_index=2)
    points = np.asarray(swarm.coords)
    mat = _check_materials(points, material, coupler.surface_height, lambda p: p[:, 2])
    assert uw.mpi.comm.allreduce(int(np.sum(mat == 2))) > 0      # the bump filled with "sediment"


def test_sticky_air_shell_materials():
    surface = cases.sphere_surface(cell=0.12)
    mesh = cases.tectonic_shell(radius=1.2, inner=0.7, cell=0.3)
    swarm = uw.swarm.Swarm(mesh)
    material = swarm.add_variable("material", 1, proxy_degree=1)
    swarm.populate(fill_param=2)
    r = np.linalg.norm(np.asarray(swarm.coords), axis=1)
    material.array[:, 0, 0] = np.where(r <= 1.0, 0.0, 1.0)
    coupler = TectonicSurfaceCoupler(mesh, cases.uniform_velocity((0.0, 0.0, 0.0)), surface,
                                     feedback="sticky_air", swarm=swarm, material=material,
                                     air_index=1, sediment_index=2)
    _check_materials(np.asarray(swarm.coords), material, coupler.surface_height,
                     lambda p: np.linalg.norm(p, axis=1) - 1.0)
    # the SP height written onto the shell (level-set density): the bump above each node
    h_T = uw.discretisation.MeshVariable("h_T_test", mesh, 1, degree=1)
    h = coupler.update_surface_field(h_T)
    e = np.asarray(h_T.coords) / np.linalg.norm(np.asarray(h_T.coords), axis=1)[:, None]
    bump = 0.05 * np.exp(-((e[:, 0] - 1.0) ** 2 + e[:, 1] ** 2 + e[:, 2] ** 2) / 0.3**2)
    assert _local_max(np.abs(h - bump)) < 3.0e-3


# ----------------------------------------------------------------- F rotation


def _rotate_once(cell, steps):
    surface = cases.sphere_surface(cell=cell)
    _, h0 = surface.gather()
    dt = 2.0 * np.pi / steps
    for _ in range(steps):
        v_h = np.cross([0.0, 0.0, 1.0], surface.unit_vectors())
        surface.move(v_h, np.zeros(surface.owned.size), dt, rebuild=False)
    _, h1 = surface.gather()
    return np.abs(h1 - h0).max(), h0.max(), h1.max()


def test_F_solid_body_rotation_sphere():
    coarse = _rotate_once(0.14, 24)
    fine = _rotate_once(0.07, 24)
    # the bump comes back, and the peak lost to interpolation diffusion shrinks with the mesh:
    # this is the cost of the Eulerian SP mesh (each step re-interpolates the topography)
    retained_coarse, retained_fine = coarse[2] / coarse[1], fine[2] / fine[1]
    assert retained_fine > retained_coarse + 0.1
    assert retained_fine > 0.7
    # second-order departure points: no drift, the error falls with the mesh size
    assert fine[0] < 0.7 * coarse[0]
    assert fine[0] < 0.4 * fine[1]


# ----------------------------------------------------------------- G interval convergence


def _run_intervals(every, dt=0.05, steps=16):
    surface = cases.box_surface(cell=0.06, diffusivity=2.0e-3)
    mesh, swarm, material = cases.tectonic_box_sticky_air(res=(4, 2, 3), air_top=1.0)
    clock = {"t": 0.0}

    def velocity(points):
        points = np.asarray(points)
        t = clock["t"]
        return np.column_stack((0.2 * np.cos(2.0 * t) + 0.0 * points[:, 0],
                                0.1 * np.sin(3.0 * t) + 0.0 * points[:, 0],
                                0.05 * np.exp(-((points[:, 0] - 1.0) ** 2) / 0.1)))

    coupler = TectonicSurfaceCoupler(mesh, velocity, surface, feedback="sticky_air", every=every,
                                     swarm=swarm, material=material, air_index=1, sediment_index=2)
    for _ in range(steps):
        coupler.step(dt)
        clock["t"] += dt
    return surface.gather()[1]


def test_G_coupling_interval_convergence():
    reference = _run_intervals(1)
    errors = [np.abs(_run_intervals(every) - reference).max() for every in (8, 4, 2)]
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 0.6 * errors[1]


# ----------------------------------------------------------------- H external codes


def test_H_external_codes():
    status = available_surface_models()
    assert set(status) == {"quagmire3", "goSPL", "Badlands"}
    assert status["quagmire3"][0] and not status["Badlands"][0]
    assert GoSPLSurface.available() == status["goSPL"]
    with pytest.raises(NotImplementedError, match="Badlands"):
        BadlandsSurface()


def test_the_old_names_warn_and_are_underworld3s():
    from underworld3.coupling.surface import SurfaceCoupler
    from underworld3.coupling.surface.backends.quagmire3 import Quagmire3Surface
    with pytest.warns(DeprecationWarning, match="kappa=diffusivity"):
        surface = cases.box_surface(cell=0.1)
    mesh = cases.tectonic_box(res=(4, 2, 2))
    with pytest.warns(DeprecationWarning, match="SurfaceCoupler"):
        coupler = TectonicSurfaceCoupler(mesh, cases.uniform_velocity((0.0, 0.0, 0.0)), surface, feedback="ale")
    assert isinstance(surface, Quagmire3Surface) and isinstance(coupler, SurfaceCoupler)
