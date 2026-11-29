r"""Exact block solves of the flow equation in topological (stack) order: hybrid IDA.

:meth:`uwsp.Quagmire.cumulative_flow` solves :math:`(\mathbf I - \mathbf D)\,\mathbf a = \mathbf v`
with a block-Jacobi preconditioner: each MPI rank solves the block of the
equation that couples its own nodes. With ILU(0) in mesh order that block solve
is approximate (it drops fill-in), so the outer iteration also has to repair
ILU's errors.

The flow graph has no cycles, so every block is triangular once its nodes are
put in flow order (every donor before its receivers, the "stack" of Braun &
Willett 2013). Solving it in that order is exact: one sweep from the sources
down, adding each node's flux to its receivers. This is the local half of
hybrid IDA (Richardson et al. 2014): the outer Richardson iteration then only
carries flux across partition boundaries, so it converges in
(number of rank boundaries crossed by the longest river) + 1 iterations; in
serial, in one.

The sweep is vectorised by *levels* (Kahn's algorithm): level 0 holds the nodes
with no donors on this rank, level :math:`\ell` the nodes whose donors are all
in earlier levels. One ``numpy.add.at`` per level moves every flux of that level
at once, so the cost is :math:`O(n N)` plus a small constant per level.
"""

import numpy as np
from petsc4py import PETSc


class FlowLevels:
    """Levels and edges of one rank's block of the flow graph.

    Parameters
    ----------
    receivers : list of int arrays
        ``receivers[k][i]``: the (k+1)-th receiver of graph-local node ``i``.
    owned : bool array
        Graph-local nodes owned by this rank.

    The edges (donor ``src``, receiver ``dst``, receiver slot ``slot``) are
    stored level by level; ``offsets[l]:offsets[l+1]`` are the edges leaving
    the nodes of level ``l``.
    """

    def __init__(self, receivers, owned):
        rec = np.asarray(receivers, dtype=np.int64)              # (N, n)
        N, n = rec.shape
        nodes = np.arange(n)
        valid = owned[None, :] & owned[rec] & (rec != nodes[None, :])
        flat_dst = rec.ravel()
        flat_valid = valid.ravel()
        slots = np.arange(N)[:, None] * n

        indegree = np.bincount(flat_dst[flat_valid], minlength=n)
        frontier = nodes[owned & (indegree == 0)]
        mark = np.zeros(n, dtype=np.int64)
        chunks, offsets = [], [0]
        visited = 0
        while frontier.size:
            edges = (slots + frontier[None, :]).ravel()
            edges = edges[flat_valid[edges]]
            if edges.size == 0:
                break
            chunks.append(edges)
            offsets.append(offsets[-1] + edges.size)
            visited += edges.size
            targets = flat_dst[edges]
            np.subtract.at(indegree, targets, 1)
            ready = targets[indegree[targets] == 0]
            # each ready node once: of repeated indices, the last assignment wins
            mark[ready] = np.arange(ready.size)
            frontier = ready[mark[ready] == np.arange(ready.size)]

        if visited != int(flat_valid.sum()):
            raise RuntimeError("flow graph has a cycle on this rank; cannot order it topologically")

        edges = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int64)
        self.slot, self.src = np.divmod(edges, n)
        self.dst = flat_dst[edges]
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.n = n

    @property
    def levels(self):
        """Edge index ranges, one per level."""
        return [slice(a, b) for a, b in zip(self.offsets[:-1], self.offsets[1:])]

    def weights(self, down_weights):
        """Edge weights in this block's edge order from ``down_weights[k][i]``."""
        return np.asarray(down_weights)[self.slot, self.src]

    def solve_down(self, values, w):
        r"""Exact solve of :math:`(\mathbf I - \mathbf D_{pp})\,\mathbf a = \mathbf v` on the owned nodes."""
        a = np.array(values, dtype=float, copy=True)
        src, dst, off = self.src, self.dst, self.offsets
        for l in range(off.size - 1):
            e = slice(off[l], off[l + 1])
            np.add.at(a, dst[e], w[e] * a[src[e]])
        return a

    def solve_up(self, values, w):
        r"""Exact solve of :math:`(\mathbf I - \mathbf D_{pp}^T)\,\mathbf b = \mathbf v` on the owned nodes."""
        b = np.array(values, dtype=float, copy=True)
        src, dst, off = self.src, self.dst, self.offsets
        for l in range(off.size - 2, -1, -1):
            e = slice(off[l], off[l + 1])
            np.add.at(b, src[e], w[e] * b[dst[e]])
        return b


class TopologicalBlockPC:
    """petsc4py Python preconditioner: block Jacobi with exact topological block solves.

    ``sp`` is the :class:`uwsp.Quagmire` that owns the flow graph; ``uphill``
    selects :math:`\\mathbf I - \\mathbf D^T` instead of :math:`\\mathbf I - \\mathbf D`.
    The levels and weights are read from ``sp`` at every application, so the
    preconditioner follows the network without a set-up step.
    """

    def __init__(self, sp, uphill=False):
        self.sp = sp
        self.uphill = uphill

    def setUp(self, pc):
        pass

    def _apply(self, x, y, uphill):
        sp = self.sp
        levels, w = sp._flow_levels()
        sp.dm.globalToLocal(x, sp.lvec)
        values = sp.lvec.array.copy()
        result = levels.solve_up(values, w) if uphill else levels.solve_down(values, w)
        sp.lvec.setArray(result)
        sp.dm.localToGlobal(sp.lvec, y, addv=PETSc.InsertMode.INSERT_VALUES)

    def apply(self, pc, x, y):
        self._apply(x, y, self.uphill)

    def applyTranspose(self, pc, x, y):
        self._apply(x, y, not self.uphill)
