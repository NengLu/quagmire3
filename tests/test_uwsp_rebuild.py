"""The faster network rebuild (docs/Flow_solver_KSP_vs_cascade.md, section 3.4).

* receivers by ``argmax`` passes equal a full lexicographic sort (both rules, 1-4
  receivers, ties on terraced surfaces);
* the downhill matrix assembled from CSR equals the sum of the per-receiver
  adjacency matrices (the former assembly), also when its values are updated in place;
* the topological block solve (``flow_pc="topological"``, hybrid IDA) is exact in
  serial (one KSP iteration), agrees with ILU(0) and the cascade, down- and uphill;
* ``upstream_area`` and ``slope`` are filled on access and are never stale: after a
  rebuild, the attributes, ``_graph_values`` of the variables and expressions that
  contain them all give the new values;
* direct writes into the MeshVariables equal writes through ``.array``.

Run with ``pytest tests/`` (serial) or ``mpiexec -n 2 pytest tests/``.
"""

import os
import sys

import numpy as np
import pytest

import underworld3 as uw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples", "Benchmarks"))
from benchmark_utils import disc_points, make_surface  # noqa: E402  (also puts uwsp on the path)
from uwsp import _topology  # noqa: E402

pytestmark = pytest.mark.level_1


def _max(value):
    from mpi4py import MPI
    return uw.mpi.comm.allreduce(float(value), op=MPI.MAX) if uw.mpi.size > 1 else float(value)


def _rough(x, y):
    return 1.0 - np.hypot(x, y) + 0.02 * np.sin(9 * x) * np.cos(7 * y)


def _terraced(x, y):
    # flats with exactly equal heights: every choice is made by the tie key
    return np.round(np.maximum(1.0 - np.hypot(x, y), 0.6), 2)


def _surface(N, rule, height, base_level=None, dx=0.05):
    x, y = disc_points(1.0, dx, jitter=0.5)
    return make_surface(x, y, np.hypot(x, y) > 1 - 1e-9, height, downhill_neighbours=N,
                        neighbour_rule=rule, base_level=base_level)


def _reference_receivers(sp):
    """The former implementation: a full lexsort of every neighbour row."""
    nodes = np.arange(sp.npoints)
    nn = sp.natural_neighbours
    h = sp._height
    nheight = h[nn]
    nheight[~sp.natural_neighbours_mask] = np.finfo(float).max
    if sp.neighbour_rule == "slope":
        distance = np.linalg.norm(sp.coords[nn] - sp.coords[:, None, :], axis=2)
        drop = h[:, None] - h[nn]
        slope = np.where(distance > 0.0, drop / np.where(distance > 0.0, distance, 1.0), 0.0)
        slope[~sp.natural_neighbours_mask] = -np.inf
        order = np.lexsort((sp._tie_key[nn], -slope), axis=-1)
    else:
        order = np.lexsort((sp._tie_key[nn], nheight), axis=-1)
    self_rank = np.where(order == 0)[1]
    index1 = nn[nodes, order[:, 0]]
    result = {1: index1}
    for n in range(2, sp.downhill_neighbours + 1):
        index_n = nn[nodes, order[:, min(n - 1, order.shape[1] - 1)]]
        index_n[self_rank < n] = index1[self_rank < n]
        result[n] = index_n
    if sp.base_level is not None:
        sea = h <= sp.base_level
        for n in result:
            result[n][sea] = nodes[sea]
    return result


@pytest.mark.parametrize("rule", ["slope", "height"])
@pytest.mark.parametrize("N", [1, 2, 3, 4])
@pytest.mark.parametrize("height", [_rough, _terraced], ids=["rough", "terraced"])
def test_receivers_equal_full_sort(rule, N, height):
    sp = _surface(N, rule, height)
    reference = _reference_receivers(sp)
    o = sp._owned
    for n in reference:
        assert np.array_equal(np.asarray(sp.down_neighbour[n])[o], reference[n][o])


@pytest.mark.parametrize("N", [1, 3])
def test_downhill_matrix_equals_sum_of_adjacencies(N):
    from petsc4py import PETSc
    sp = _surface(N, "slope", _rough, base_level=0.3)

    def former_assembly():
        nodes = np.arange(sp.npoints)
        indptr = np.arange(0, sp.npoints + 1, dtype=PETSc.IntType)
        total = None
        for k in range(N):
            down = sp.down_neighbour[k + 1]
            m = sp._adjacency_matrix_template()
            m.setValuesLocalCSR(indptr, down, np.where(down == nodes, 0.0, 1.0))
            m.assemble()
            w = sp.gvec.duplicate()
            sp.lvec.setArray(sp.down_weights[k])
            sp.dm.localToGlobal(sp.lvec, w)
            m.transpose()                       # in place: rows = receivers
            m.diagonalScale(R=w)
            if total is None:
                total = m
            else:
                total.axpy(1.0, m, structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
        return total

    for step in range(2):          # the second change keeps the receivers: values updated in place
        reference = former_assembly()
        reference.axpy(-1.0, sp.downhillMat, structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
        assert reference.norm() < 1e-14
        h = sp._graph_values(sp.topography)
        sp._set_height(h * (1.0 + 1.0e-7))
    assert sp.flow_stats.get("pattern_reused", 0) >= 1


@pytest.mark.parametrize("N", [1, 3])
def test_topological_block_solve(N):
    sp = _surface(N, "slope", _rough, dx=0.04)
    v = np.asarray(sp.area) * (1.0 + np.asarray(sp.coords)[:, 0] ** 2)
    o = sp._owned
    for uphill in (False, True):
        sp.flow_pc = "topological"
        a, its = sp.cumulative_flow(v, uphill=uphill, return_iterations=True, method="ksp")
        sp.flow_pc = "ilu"
        b, its_ilu = sp.cumulative_flow(v, uphill=uphill, return_iterations=True, method="ksp")
        c, hops = sp.cumulative_flow(v, uphill=uphill, return_iterations=True, method="cascade")
        scale = _max(np.max(np.abs(c[o])))
        assert _max(np.max(np.abs(a[o] - b[o]))) < 1e-10 * scale
        assert _max(np.max(np.abs(a[o] - c[o]))) < 1e-7 * scale
        if uw.mpi.size == 1:
            assert its == 1                      # exact block solve: no outer iterations needed
        assert its <= its_ilu and its < hops
    assert sp.flow_stats["fallbacks"] == 0


def test_fields_filled_on_access_are_never_stale():
    sp = _surface(2, "slope", _rough)
    h0 = sp._graph_values(sp.topography)
    for factor in (1.0, 2.0, 3.0):
        sp._set_height(h0 * factor)
        o = sp._owned
        area = sp.cumulative_flow(sp.area)
        gradient = _topology.nodal_gradient(sp._height, sp._tris, sp._tri_area, sp._tri_grad, sp.npoints)
        slope = np.linalg.norm(gradient, axis=1)
        # through _graph_values of the variables, without touching the attributes first
        assert _max(np.max(np.abs(sp._graph_values(sp._upstream_area_var)[o] - area[o]))) < 1e-10
        assert _max(np.max(np.abs(sp._graph_values(sp._slope_var)[o] - slope[o]))) < 1e-12
        # an expression that contains them
        expr = sp._slope_var.sym[0] * 2.0 + sp._upstream_area_var.sym[0]
        assert _max(np.max(np.abs(sp._graph_values(expr)[o] - (2.0 * slope[o] + area[o])))) < 1e-9
        # the attributes, read like a user would
        values = np.asarray(sp.slope.array[:, 0, 0])
        assert _max(np.max(np.abs(values[sp._var_index] - slope[o]))) < 1e-12
        values = np.asarray(sp.upstream_area.array[:, 0, 0])
        assert _max(np.max(np.abs(values[sp._var_index] - area[o]))) < 1e-10


def test_direct_write_equals_array_write():
    sp = _surface(1, "slope", _rough)
    values = sp._sync(np.sin(np.arange(sp.npoints) * 0.37) + sp.coords[:, 0])
    out_fast = uw.discretisation.MeshVariable("fast_w", sp.mesh, 1, degree=1)
    out_slow = uw.discretisation.MeshVariable("slow_w", sp.mesh, 1, degree=1)
    sp._write_variable(out_fast, values)
    slow = np.array(out_slow.array[:, 0, 0])
    slow[sp._var_index] = values[sp._owned]
    out_slow.array[:, 0, 0] = slow
    assert np.array_equal(np.asarray(out_fast.array[:, 0, 0]), np.asarray(out_slow.array[:, 0, 0]))
    # and the mesh variable is seen by underworld3's evaluation
    fast_eval = np.asarray(uw.function.evaluate(out_fast.sym[0], out_fast.coords)).reshape(-1)
    assert np.allclose(fast_eval, np.asarray(out_fast.array[:, 0, 0]))
