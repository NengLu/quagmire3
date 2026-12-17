"""quagmire3's mesh helpers are deprecated aliases of underworld3's, and still work.

* ``mesh_from_points`` is ``DelaunayMesh`` with the ``Outflow`` boundary on the
  ``bmask=False`` points, which Quagmire routes water out through;
* ``extract_surface`` and ``icosahedral_points`` are underworld3's;
* a field on a sphere written with ``write_surface_timestep`` comes back through
  ``load_surface_mesh`` and ``read_surface_field`` with all three coordinates.

Run with ``pytest tests/`` (serial) or ``mpiexec -n 2 pytest tests/``.
"""

import os
import sys

import numpy as np
import pytest

import underworld3 as uw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import quagmire3  # noqa: E402

pytestmark = pytest.mark.level_1


def _shared(tmp_path):
    return uw.mpi.comm.bcast(str(tmp_path) if uw.mpi.rank == 0 else None, root=0)


def test_mesh_from_points_routes_out_through_the_bmask_points():
    rng = np.random.default_rng(1)
    interior = rng.uniform(0.1, 0.9, size=(200, 2))
    angle = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
    ring = 0.5 + 0.5 * np.column_stack((np.cos(angle), np.sin(angle)))
    xy = np.vstack((interior, ring))
    bmask = np.r_[np.ones(len(interior), bool), np.zeros(len(ring), bool)]
    with pytest.warns(DeprecationWarning, match="DelaunayMesh"):
        mesh = quagmire3.mesh_from_points(xy[:, 0], xy[:, 1], bmask=bmask)
    sp = quagmire3.Quagmire(mesh, downhill_neighbours=1)
    outflow = sp.coords[sp._owned][~sp.bmask[sp._owned]]
    on_ring = np.isclose(np.linalg.norm(outflow - 0.5, axis=1), 0.5)
    assert np.all(on_ring)
    assert uw.mpi.comm.allreduce(len(outflow)) == len(ring)


def test_extract_surface_and_icosahedral_points_are_underworld3s():
    shell = uw.meshing.SphericalShell(radiusOuter=1.0, radiusInner=0.55, cellSize=0.3)
    with pytest.warns(DeprecationWarning, match="mesh.extract_surface"):
        surface = quagmire3.extract_surface(shell, "Upper")
    assert surface.dim == 2 and surface.cdim == 3
    with pytest.warns(DeprecationWarning, match="icosahedral_points"):
        points = quagmire3.icosahedral_points(2)
    assert np.array_equal(points, uw.meshing.icosahedral_points(2))


def test_a_field_on_a_sphere_survives_writing_and_reading(tmp_path):
    out = _shared(tmp_path)
    mesh = uw.meshing.SphericalManifold(radius=1.0, cellSize=0.4)
    h = uw.discretisation.MeshVariable("h", mesh, 1, degree=1)
    h.array[:, 0, 0] = np.asarray(h.coords)[:, 2]
    with pytest.warns(DeprecationWarning):
        quagmire3.write_surface_timestep(mesh, "sphere", 0, outputPath=out, meshVars=[h])
    with pytest.warns(DeprecationWarning):
        assert quagmire3.fix_manifold_xdmf(os.path.join(out, "sphere.mesh.00000.xdmf")) is False
    with pytest.warns(DeprecationWarning):
        loaded = quagmire3.load_surface_mesh(os.path.join(out, "sphere.mesh.00000.h5"))
    assert loaded.cdim == 3
    back = uw.discretisation.MeshVariable("h_back", loaded, 1, degree=1)
    with pytest.warns(DeprecationWarning):
        quagmire3.read_surface_field(back, os.path.join(out, "sphere.mesh.h.00000.h5"))
    error = np.abs(np.asarray(back.array)[:, 0, 0] - np.asarray(back.coords)[:, 2])
    assert uw.mpi.comm.allreduce(float(error.max(initial=0.0)), op=_max()) < 1.0e-12


def _max():
    from mpi4py import MPI
    return MPI.MAX
