r"""Flow routing: the river network that the models run on (``quagmire3.flow``).

Quagmire (Moresi, Mather, Beucher; https://github.com/underworldcode/quagmire)
routes water and sediment down a topographic surface :math:`h(x, y)` using a
sparse *downhill matrix* :math:`\mathbf{D}` built on the node graph of a mesh.
This module rebuilds that machinery on top of an underworld3 mesh:

* the mesh comes from :mod:`underworld3.meshing` (gmsh), not from stripy;
* the node graph, cell table, nodal areas, nodal gradient and boundary nodes
  are read from the mesh's DMPlex (:class:`quagmire3.mesh.MeshTopology`);
* fields are :class:`underworld3.discretisation.MeshVariable` objects, so every
  result can be used directly in sympy expressions (``var.sym``), in
  :func:`underworld3.function.evaluate`, and in underworld3 solvers;
* the slope :math:`|\nabla h|` is a lumped (area-weighted) nodal gradient, or
  optionally an L2 projection (:class:`underworld3.systems.Projection`), and hillslope diffusion is
  :class:`underworld3.systems.Diffusion` acting on ``topography`` directly.

Flow routing
------------

Each node :math:`i` sends its flux to its :math:`N` lowest edge neighbours
:math:`d_k(i)` (``downhill_neighbours``), weighted by the square root of the
slope towards each,

.. math::

    w_{ik} = \frac{\sqrt{s_{ik}}}{\sum_k \sqrt{s_{ik}}}, \qquad
    s_{ik} = \frac{|h_i - h_{d_k(i)}|}{|\mathbf{x}_i - \mathbf{x}_{d_k(i)}|},

so that :math:`D_{d_k(i),\,i} = w_{ik}`. A node with no lower neighbour (a pit,
or an outflow node on the boundary) has an empty column. The upstream integral
of a field :math:`f` is the sum of the downhill cascade

.. math::

    \int_{\mathrm{up}} f \, dA \approx \sum_{n \ge 0} \mathbf{D}^n (f A),

where :math:`A` is the lumped nodal area. With :math:`f = 1` this is the
upstream (drainage) area.

Contents
--------

* :class:`Quagmire`: the surface, its downhill matrix, upstream integrals,
  pit filling, catchments and smoothing;
* :class:`FlowLevels`, :class:`TopologicalBlockPC`: exact block solves of the flow
  equation in flow order (hybrid IDA), the KSP preconditioner of :class:`Quagmire`;
* :func:`natural_neighbour_table`, :func:`ntriw`: Quagmire's node-graph layout.

Reference: Quagmire, Copyright 2016-2020 Louis Moresi, Ben Mather, Romain
Beucher (LGPL-3.0). UW3 version: Neng Lu, ANU.
"""

from contextlib import contextmanager
from time import perf_counter

import numpy as np
import sympy
from petsc4py import PETSc
from mpi4py import MPI

import underworld3 as uw

from .mesh.topology import MeshTopology, mesh_topology
from .units import to_model
from ._view import Viewable, form, record

__all__ = ["Quagmire", "FlowLevels", "TopologicalBlockPC", "natural_neighbour_table", "ntriw"]


# =============================================================== node-graph layout
#
# Quagmire's node-graph layout and its ``ntriw``. The vertex graph itself (cells,
# edges, areas, gradients, boundary vertices) is :class:`quagmire3.mesh.MeshTopology`.

def natural_neighbour_table(edges, npoints):
    """Pack the edge graph into Quagmire's natural-neighbour layout.

    Returns
    -------
    neighbours : numpy.ndarray of int, shape (npoints, max_count + 1)
        Row ``i`` is ``[i, n_1, n_2, ..., -1, -1]``: the node itself first,
        then its edge neighbours, padded with ``-1``.
    count : numpy.ndarray of int, shape (npoints,)
        Number of valid entries in each row, the node itself included.
    """
    pairs = np.vstack((edges, edges[:, ::-1]))
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]

    degree = np.bincount(pairs[:, 0], minlength=npoints)
    first = np.zeros(npoints, dtype=np.int64)
    first[1:] = np.cumsum(degree)[:-1]
    column = np.arange(pairs.shape[0]) - first[pairs[:, 0]] + 1

    neighbours = np.full((npoints, degree.max() + 1), -1, dtype=PETSc.IntType)
    neighbours[:, 0] = np.arange(npoints)
    neighbours[pairs[:, 0], column] = pairs[:, 1]

    return neighbours, degree + 1


def ntriw(x, y, simplices):
    r"""Pointwise area and triangle count of a triangulation.

    Vectorised drop-in for ``quagmire._fortran.ntriw``. Each triangle gives a
    third of its area to each of its vertices.

    Parameters
    ----------
    x, y : numpy.ndarray, shape (n,)
        Vertex coordinates.
    simplices : numpy.ndarray of int, shape (n_tri, 3)
        Zero-based vertex indices.

    Returns
    -------
    area : numpy.ndarray, shape (n,)
    weight : numpy.ndarray of int, shape (n,)
        Number of triangles touching each vertex.
    """
    simplices = np.asarray(simplices, dtype=np.int64)
    v1x = x[simplices[:, 1]] - x[simplices[:, 0]]
    v1y = y[simplices[:, 1]] - y[simplices[:, 0]]
    v2x = x[simplices[:, 0]] - x[simplices[:, 2]]
    v2y = y[simplices[:, 0]] - y[simplices[:, 2]]
    doubled_area = np.abs(v1x * v2y - v1y * v2x)

    area = np.zeros(x.shape[0])
    weight = np.zeros(x.shape[0], dtype=np.int32)
    for k in range(3):
        np.add.at(area, simplices[:, k], doubled_area / 6.0)
        np.add.at(weight, simplices[:, k], 1)
    return area, weight


# =============================================================== flow-order block solve
#
# Exact block solves of the flow equation in topological (stack) order: hybrid IDA.
#
# :meth:`Quagmire.cumulative_flow` solves :math:`(\mathbf I - \mathbf D)\,\mathbf a = \mathbf v`
# with a block-Jacobi preconditioner: each MPI rank solves the block of the
# equation that couples its own nodes. With ILU(0) in mesh order that block solve
# is approximate (it drops fill-in), so the outer iteration also has to repair
# ILU's errors.
#
# The flow graph has no cycles, so every block is triangular once its nodes are
# put in flow order (every donor before its receivers, the "stack" of Braun &
# Willett 2013). Solving it in that order is exact: one sweep from the sources
# down, adding each node's flux to its receivers. This is the local half of
# hybrid IDA (Richardson et al. 2014): the outer Richardson iteration then only
# carries flux across partition boundaries, so it converges in
# (number of rank boundaries crossed by the longest river) + 1 iterations; in
# serial, in one.
#
# The sweep is vectorised by *levels* (Kahn's algorithm): level 0 holds the nodes
# with no donors on this rank, level :math:`\ell` the nodes whose donors are all
# in earlier levels. One ``numpy.add.at`` per level moves every flux of that level
# at once, so the cost is :math:`O(n N)` plus a small constant per level.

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

    ``sp`` is the :class:`Quagmire` that owns the flow graph; ``uphill``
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


# =============================================================== the surface

class Quagmire(Viewable):
    r"""Flow routing, upstream integrals and pit handling on a 2D underworld3 mesh.

    Parameters
    ----------
    mesh : underworld3.discretisation.Mesh
        A surface mesh (``dim=2``): a flat 2D mesh (triangles or
        quadrilaterals), for example from
        :func:`underworld3.meshing.UnstructuredSimplexBox` or
        :func:`underworld3.meshing.Annulus`, or a 2-manifold in 3-D
        (``cdim=3``) such as :func:`underworld3.meshing.SphericalManifold` or
        ``shell.extract_surface("Upper")``. On a manifold the slope is the
        surface gradient and distances are straight-line (chord) distances
        between neighbouring nodes.
    downhill_neighbours : int, default=2
        Number :math:`N` of lowest neighbours that share each node's flux.
        ``1`` is classic steepest-descent (D8-like) routing.
    outflow_boundaries : sequence of str, optional
        Names of the mesh boundaries (``mesh.boundaries``) through which water
        and sediment may leave. Default: the ``Outflow`` boundary of a mesh
        built from points (:func:`quagmire3.DelaunayMesh`), otherwise every
        external boundary. Nodes on the
        remaining boundaries are treated as interior, so a pit there is a low
        point rather than an outflow. A closed surface (``SphericalManifold``)
        has no boundary; use ``base_level`` there.
    base_level : float, optional
        Sea level. Nodes at or below it are outflow (sink) nodes, like the
        outflow boundary: water reaching the sea leaves the river network and
        there is no erosion there. Re-applied after every topography change.
    slope_method : {"nodal", "projection"}, default="nodal"
        How ``slope`` is computed after each topography change. ``"nodal"``:
        the length of the area-weighted average of the cell gradients at each
        node (a lumped-mass projection, no solve; Quagmire's nodal gradient).
        ``"projection"``: an L2 projection of :math:`|\nabla h|` with
        :class:`underworld3.systems.Projection` (consistent mass, one linear
        solve per rebuild; slow on large meshes).
    neighbour_rule : {"slope", "height"}, default="slope"
        How the ``downhill_neighbours`` receivers of each node are chosen.
        ``"slope"`` (default): the steepest neighbours, by height drop /
        distance (steepest descent, D8-like). ``"height"``: the lowest
        neighbours, as in the original Quagmire; on an unstructured mesh a
        longer edge can win over the steepest direction, so flow paths
        zig-zag, spiral on ring meshes and misplace divides
        (examples/2_Benchmarks_Analytic/B1, B1.2, B3, B5). Pass ``"height"`` to reproduce
        Quagmire.
    verbose : bool, default=False
        Report timings of each rebuild.
    flow_solver : {"ksp", "cascade"}, default="ksp"
        How :meth:`cumulative_flow` solves :math:`(\mathbf I - \mathbf D)\,\mathbf a = \mathbf v`.
        ``"ksp"``: a preconditioned PETSc solve (Richardson + block-Jacobi
        ILU(0), as in IDA, Richardson et al. 2014), warm-started from the
        previous result of the same quantity; falls back to the cascade if it
        does not converge. ``"cascade"``: Quagmire's series
        :math:`\sum_n \mathbf D^n \mathbf v`, one mat-vec per hop of the longest
        flow path. Same result (examples/6_Performance/P1, docs/IDA_vs_Quagmire.md).
        The KSP can be tuned with PETSc options under the prefix ``quagmire3_flow_``
        (e.g. ``-quagmire3_flow_ksp_type gmres``; ``-uwsp_flow_...`` before 2026-12-17). Set ``sp.flow_warm_start = False``
        to start every solve from zero; ``sp.flow_stats`` counts solves,
        iterations and cascade fallbacks.
    flow_pc : {"auto", "topological", "ilu"}, default="auto"
        Block-Jacobi sub-solve of the KSP. ``"topological"``: each rank solves
        its block exactly, sweeping its nodes in flow order (hybrid IDA,
        :class:`TopologicalBlockPC`), so the KSP converges in one iteration in serial;
        in parallel it needs one more iteration per partition boundary that a
        river crosses. ``"ilu"``: PETSc's ILU(0) in mesh order (the earlier
        default; 1-50 iterations in serial). ``"auto"``: ``"topological"`` on one
        rank, ``"ilu"`` on several, where rivers that zig-zag along partition
        cuts set the iterations of both and ILU(0)'s compiled application is
        cheaper than the numpy sweep (examples/6_Performance/P1, P2).

    Notes
    -----
    **Rebuild cost** (docs/Flow_solver_KSP_vs_cascade.md, section 3). After
    each height change the network is rebuilt with: cached neighbour distances;
    receivers by ``argmax`` passes instead of a full sort; one CSR assembly of
    :math:`\mathbf D^T` and one transpose (values updated in place when the
    receivers have not changed); direct writes into the PETSc vectors of the
    MeshVariables. ``upstream_area`` and ``slope`` are filled *on access*: the
    graph arrays are kept and written into the MeshVariables (and the nodal
    slope computed) only when the attribute is read or a quagmire3 model evaluates
    them. Call :meth:`refresh_fields` before handing ``mesh.vars`` to code that
    reads the variables without going through these attributes.

    Attributes
    ----------
    topography : MeshVariable
        Height :math:`h` (P1). Change it inside :meth:`deform_topography` (or with
        :meth:`set_topography`) so that the flow network is rebuilt.
    slope : MeshVariable
        :math:`|\nabla h|`, recomputed after each topography change (see ``slope_method``).
    upstream_area : MeshVariable
        Drainage area, the upstream integral of 1.
    nodal_area : MeshVariable
        Lumped nodal area :math:`A_i` (Quagmire's ``pointwise_area``).
    mask : MeshVariable
        1 on interior nodes, 0 on outflow-boundary nodes.

    Examples
    --------
    >>> mesh = uw.meshing.Annulus(radiusOuter=7.0, radiusInner=0.0, cellSize=0.2)
    >>> sp = Quagmire(mesh, downhill_neighbours=2)
    >>> x, y = mesh.X
    >>> sp.set_topography(sympy.exp(-0.025 * (x**2 + y**2) ** 2))
    >>> Q = sp.upstream_integral(sp.topography.sym[0] ** 2, name="Q")
    >>> stream_power = Q.sym[0] ** 2 * sp.slope.sym[0] * sp.mask.sym[0]
    """

    def __init__(self, mesh, downhill_neighbours=2, outflow_boundaries=None, base_level=None,
                 slope_method="nodal", verbose=False, neighbour_rule="slope", flow_solver="ksp",
                 flow_pc="auto", outflow_mask=None, depression_routing=None, flat_routing="gradients",
                 flat_tolerance=0.0):
        self._mesh = mesh
        if mesh.dim != 2:
            raise ValueError(
                f"Quagmire flow routing needs a surface mesh (dim=2), got dim={mesh.dim}")

        self._downhill_neighbours = int(downhill_neighbours)
        self._outflow_boundaries = outflow_boundaries
        if depression_routing not in (None, "least_cost"):
            raise ValueError(f"depression_routing must be None or 'least_cost', got {depression_routing!r}")
        self.depression_routing = depression_routing
        if flat_routing not in (None, "gradients"):
            raise ValueError(f"flat_routing must be None or 'gradients', got {flat_routing!r}")
        self.flat_routing = flat_routing
        self.flat_tolerance = float(to_model(flat_tolerance, "m"))
        self.water_level = None             # graph array: the level water stands at (least_cost routing)
        self.depression_nodes = None        # graph array: nodes under water level (least_cost routing)
        self.base_level = None if base_level is None else float(to_model(base_level, "m"))
        if slope_method not in ("nodal", "projection"):
            raise ValueError(f"slope_method must be 'nodal' or 'projection', got {slope_method!r}")
        self.slope_method = slope_method
        if neighbour_rule not in ("height", "slope"):
            raise ValueError(f"neighbour_rule must be 'height' or 'slope', got {neighbour_rule!r}")
        # "slope": the steepest neighbours (height drop / distance); "height": the lowest (Quagmire)
        self.neighbour_rule = neighbour_rule
        if flow_solver not in ("ksp", "cascade"):
            raise ValueError(f"flow_solver must be 'ksp' or 'cascade', got {flow_solver!r}")
        self.flow_solver = flow_solver
        # KSP state: I - D^T is assembled with the network and I - D is its transpose;
        # previous solutions are kept per warm-start key
        self._flow_ksp = {}
        self.flow_pc = flow_pc
        self._flow_ops = {}
        self._flow_guess = {}
        # network state: bumped by every rebuild; caches below are keyed on it
        self._network_version = 0
        self._receivers = None              # (N, npoints) receivers of the current network
        self._U = None                      # D^T (rows: donors), assembled from CSR
        self._IU = None                     # I - D^T
        self._ops_version = -1
        self._levels = None                 # FlowLevels of this rank's block
        self._levels_version = -1
        self._uphill1 = None
        self._uphill1_version = -1
        self._cached_points = {}
        # lazily written fields: graph arrays kept until the MeshVariable is read
        self._pending = {}
        self._graph_cache = {}
        self._subdm_cache = {}
        self.flow_stats = {"solves": 0, "iterations": 0, "fallbacks": 0}
        self.flow_warm_start = True        # use the warm_start keys of cumulative_flow
        self.verbose = verbose
        self.timings = {}
        self.downhillMat = None

        self._init_model()
        if outflow_mask is not None:
            self.set_outflow_mask(outflow_mask)

    @property
    def flow_pc(self):
        """Block-Jacobi sub-solve of the flow KSP: ``"auto"``, ``"topological"`` (exact) or ``"ilu"``."""
        return self._flow_pc

    @property
    def flow_pc_in_use(self):
        """The sub-solve ``flow_pc`` resolves to on this run (``"auto"``: topological on one rank)."""
        if self._flow_pc == "auto":
            return "topological" if self._mesh.dm.comm.size == 1 else "ilu"
        return self._flow_pc

    @flow_pc.setter
    def flow_pc(self, value):
        if value not in ("auto", "topological", "ilu"):
            raise ValueError(f"flow_pc must be 'auto', 'topological' or 'ilu', got {value!r}")
        self._flow_pc = value
        for ksp in getattr(self, "_flow_ksp", {}).values():
            ksp.destroy()
        self._flow_ksp = {}

    # ------------------------------------------------------------------ setup

    @property
    def mesh(self):
        """The underworld3 mesh that carries the surface."""
        return self._mesh

    def _init_model(self):
        mesh = self._mesh

        self.topography = uw.discretisation.MeshVariable("h", mesh, 1, degree=1, varsymbol=r"h")
        self._slope_var = uw.discretisation.MeshVariable(
            "slope", mesh, 1, degree=1, varsymbol=r"\left| \nabla h \right|"
        )
        self._upstream_area_var = uw.discretisation.MeshVariable("A_up", mesh, 1, degree=1, varsymbol=r"A")
        self.nodal_area = uw.discretisation.MeshVariable("A_node", mesh, 1, degree=1, varsymbol=r"A_i")
        self.mask = uw.discretisation.MeshVariable("mask", mesh, 1, degree=1, varsymbol=r"\mathcal{M}")

        self._slope_solver = None
        if self.slope_method == "projection":
            grad_h = self.topography.gradient()
            self._slope_solver = uw.systems.Projection(mesh, self._slope_var)
            # On a manifold the gradient has cdim (embedding) components and is
            # tangent to the surface, so the same sum gives the surface slope.
            self._slope_solver.uw_function = sympy.sqrt(sum(g**2 for g in grad_h))
            self._slope_solver.smoothing = 1.0e-6

        t = perf_counter()
        self._build_node_graph()
        self._build_rbf_weights()
        self._report("node graph", t)

    def _build_node_graph(self):
        """The node graph: underworld3's vertex graph of the mesh with one layer of overlap.

        Flow routing needs the *complete* neighbourhood of every owned node.
        The solver DM is not overlapped, so a node on a partition seam does not
        see the cells beyond it. The graph therefore lives on
        :class:`quagmire3.mesh.MeshTopology` with ``overlap=1``, a
        clone of the mesh DM with one P1 dof per vertex, as Quagmire used an
        overlapped DM. Graph node ``i`` is vertex ``i`` of that topology.
        """
        mesh = self._mesh

        self._graph = MeshTopology(mesh, overlap=1)
        dm = self._graph.dm
        self.dm = dm
        self.gvec = dm.createGlobalVector()
        self.lvec = dm.createLocalVector()
        self._DX0 = self.gvec.duplicate()
        self._DX1 = self.gvec.duplicate()
        self._dDX = self.gvec.duplicate()
        self.npoints = self.lvec.getSize()

        # Ghost nodes belong to another rank, so the row map sends their matrix rows
        # to -1 (dropped by MatSetValuesLocal); columns keep the true global index.
        ghost = ~self._graph.owned
        self._owned = np.where(~ghost)[0]
        self._owned_mask = ~ghost

        self.lgmap_col = dm.getLGMap()
        row = self.lgmap_col.indices.copy()
        row[ghost] = -1
        self.lgmap_row = PETSc.LGMap().create(row, comm=dm.comm)
        self.sizes = (self.gvec.getSizes(), self.gvec.getSizes())

        self.coords = self._graph.coords
        self._cells = self._graph.cells
        self.natural_neighbours, self.natural_neighbours_count = natural_neighbour_table(
            self._graph.edges, self.npoints
        )
        self.natural_neighbours_mask = self.natural_neighbours != -1
        if not np.array_equal(self.natural_neighbours[:, 0], np.arange(self.npoints)):
            raise RuntimeError("natural_neighbours must list each node itself in column 0")

        # Geometry of every edge, computed once (the surface mesh does not move):
        # neighbour distances, and the tie key that orders equal heights or slopes by
        # position rather than by local node order (partition-independent networks).
        weights = np.array([0.7548776662466927, 0.5698402909980532, 0.4301597090019468])
        self._tie_key = self.coords @ weights[: self.coords.shape[1]]
        self._nb_safe = np.where(self.natural_neighbours_mask, self.natural_neighbours, 0)
        self._nb_distance = np.linalg.norm(self.coords[self._nb_safe] - self.coords[:, None, :], axis=2)
        self._nb_tie = np.where(self.natural_neighbours_mask, self._tie_key[self._nb_safe], np.inf)

        self.area = self._graph.lumped_area

        names = [b.name for b in mesh.boundaries]
        if self._outflow_boundaries is not None:
            outflow = list(self._outflow_boundaries)
        elif "Outflow" in names:
            # point-cloud meshes (quagmire3.DelaunayMesh): the bmask=False nodes
            outflow = ["Outflow"]
        else:
            outflow = ["All_Boundaries"] if "All_Boundaries" in names else []
        self._outflow_names = outflow
        self._boundary_mask = np.ones(self.npoints, dtype=bool)
        if outflow:
            self._boundary_mask[self._graph.boundary_vertices(*outflow)] = False
        self._edge_mask = self._boundary_mask.copy()           # the outflow boundaries alone
        self._sink_mask = np.zeros(self.npoints, dtype=bool)   # interior outflow nodes (lagoons, lakes)
        self.bmask = self._boundary_mask.copy()

        # an owned node is on this rank's part of the mesh: a row of the P1 variables' arrays
        self._var_index = np.asarray(self._graph.mesh_vertex[self._owned], dtype=np.int64)

        self._write_variable(self.nodal_area, self.area)
        self._write_variable(self.mask, self.bmask.astype(float))

    def describe(self):
        """The surface and how it routes water, as a record in underworld3's form. Collective."""
        n = int(uw.mpi.comm.allreduce(np.size(self._owned)))
        sinks = bool(uw.mpi.comm.allreduce(bool(np.any(self._sink_mask)), op=MPI.LOR))
        outflow = f"the boundaries {', '.join(self._outflow_names)}" if self._outflow_names else "no boundary"
        if self.base_level is not None:
            outflow += f"; the sea, below base level {self.base_level:.6g}"
        if sinks:
            outflow += "; an outflow mask (lagoons, lakes)"
        rule = "steepest" if self.neighbour_rule == "slope" else "lowest"
        solver = f"ksp (preconditioner {self.flow_pc})" if self.flow_solver == "ksp" else "cascade"
        return record(
            "surface", type(self).__name__, "Flow routing, upstream integrals and pit handling on the mesh.",
            facts={"nodes": f"{n}, " + ("in the plane" if self.mesh.cdim == 2 else "on a 2-manifold in 3-D"),
                   "outflow": outflow,
                   "receivers": f"the {self.downhill_neighbours} {rule} neighbours of each node",
                   "upstream integrals": solver,
                   "depressions": "least-cost routing" if self.depression_routing else "pits are sinks",
                   "flats": "routed down the flat's gradients" if self.flat_routing else "not treated",
                   "slope": f"{self.slope_method}",
                   "values": "model units"},
            forms={"weights": form(r"w_{ik}", r"\frac{\sqrt{s_{ik}}}{\sum_k \sqrt{s_{ik}}}",
                                   "w_ik = sqrt(s_ik) / sum_k sqrt(s_ik)",
                                   "share of node i's flux sent to its k-th receiver d_k(i)"),
                   "slopes": form(r"s_{ik}", r"\frac{|h_i - h_{d_k(i)}|}{|\mathbf{x}_i - \mathbf{x}_{d_k(i)}|}",
                                  "s_ik = |h_i - h_d_k(i)| / |x_i - x_d_k(i)|"),
                   "upstream integral": form(r"\int_{\mathrm{up}} f \, dA",
                                             r"(\mathbf{I} - \mathbf{D})^{-1} (f \, a)",
                                             "integral upstream of f dA = (I - D)^-1 (f a)",
                                             "D: the downhill matrix, D_{d_k(i), i} = w_ik; a: the nodal areas")})

    # -------------------------------------------------------------- transfers

    def _sync(self, vector):
        """Fill the ghost entries of a graph-local array from their owners."""
        if self.dm.comm.size == 1:
            return np.array(vector, dtype=float, copy=True)        # serial: no ghosts
        self.lvec.setArray(vector)
        self.dm.localToGlobal(self.lvec, self.gvec)
        self.dm.globalToLocal(self.gvec, self.lvec)
        return self.lvec.array.copy()

    def _graph_values(self, fn):
        """A field as a graph-local array.

        ``fn`` may be a P1 scalar MeshVariable on this mesh, a sympy expression
        (evaluated at the node coordinates), a number, or an array over the
        local dofs of a P1 variable.
        """
        fn = to_model(fn)                       # a quantity (e.g. heights in m) to model units
        nvar = self.topography.coords_nd.shape[0]
        if isinstance(fn, uw.discretisation.MeshVariable) and fn.mesh is self._mesh \
                and fn.degree == 1 and fn.num_components == 1:
            cached = self._cached_graph_values(fn)
            if cached is not None:
                return cached
            values = np.asarray(fn.array[:, 0, 0])
        elif isinstance(fn, np.ndarray):
            values = fn.reshape(-1)
        elif np.isscalar(fn):
            values = np.full(nvar, float(fn))
        else:
            # an expression may contain upstream_area or slope: make sure they are written
            self.refresh_fields()
            if isinstance(fn, uw.discretisation.MeshVariable):
                fn = fn.sym[0]
            values = self._nodal_values(fn)
            if values is None:
                values = uw.function.evaluate(fn, self.topography.coords_nd)
                values = np.asarray(values).reshape(nvar, -1)[:, 0]
        if values.shape[0] != nvar:
            raise ValueError(f"Expected {nvar} nodal values, got {values.shape[0]}")

        graph = np.zeros(self.npoints)
        graph[self._owned] = values[self._var_index]
        return self._sync(graph)

    def _nodal_values(self, fn):
        """Fast path: an expression in coordinates and P1 scalar variables, evaluated at the nodes.

        At the P1 nodes such an expression is just a function of the nodal
        values, so it is lambdified over the variable arrays instead of going
        through :func:`underworld3.function.evaluate` (point location and a JIT
        compile). Returns ``None`` for anything else (other variables,
        derivatives, ...), which then takes the general route.
        """
        from underworld3.function.expressions import _unwrap_for_compilation

        try:
            expr = sympy.sympify(_unwrap_for_compilation(fn, keep_constants=False, return_self=False))
        except Exception:
            return None
        if expr.has(sympy.Derivative):
            return None

        coords = np.asarray(self.topography.coords_nd)
        symbols, arrays = [], []
        replace = {}
        for k, x_k in enumerate(self._mesh.X):
            dummy = sympy.Dummy(f"x{k}")
            replace[x_k] = dummy
            symbols.append(dummy)
            arrays.append(coords[:, k])
        for var in self._mesh.vars.values():
            if var.degree == 1 and var.num_components == 1 and var.continuous \
                    and expr.has(var.sym[0]):
                dummy = sympy.Dummy(var.clean_name if hasattr(var, "clean_name") else "v")
                replace[var.sym[0]] = dummy
                symbols.append(dummy)
                arrays.append(np.asarray(var.array[:, 0, 0]))
        expr = expr.xreplace(replace)
        if not expr.free_symbols <= set(symbols) or expr.atoms(sympy.Function) - {
                f for f in expr.atoms(sympy.Function) if not isinstance(type(f), sympy.core.function.UndefinedFunction)}:
            return None
        try:
            values = sympy.lambdify(symbols, expr, "numpy")(*arrays)
        except Exception:
            return None
        return np.broadcast_to(np.asarray(values, dtype=float), (coords.shape[0],)).copy()

    def _write_variable(self, variable, graph_values):
        """Copy a graph-local array into a P1 scalar MeshVariable.

        Writes straight into the variable's PETSc local vector, with a cached
        sub-DM for the ghost update. ``variable.array[...] = ...`` does the same
        through underworld3's array callback, which builds a new sub-DM on every
        write and costs ~60 ms per field at 126k nodes; it is the fallback when the
        variable has units or the underworld3 internals differ.
        """
        try:
            self._write_variable_fast(variable, graph_values)
        except (AttributeError, TypeError):
            values = np.array(variable.array[:, 0, 0])
            values[self._var_index] = graph_values[self._owned]
            variable.array[:, 0, 0] = values
        self._remember_graph_values(variable, graph_values)

    def _write_variable_fast(self, variable, graph_values):
        if getattr(variable, "units", None) is not None or variable.num_components != 1:
            raise AttributeError("not a plain scalar variable")
        mesh = self._mesh
        base = getattr(variable, "_base_var", variable)      # underworld3's EnhancedMeshVariable wraps it
        base._set_vec(available=True)
        mesh._dm_initialized = True
        lvec = base._lvec
        lvec.array[self._var_index] = graph_values[self._owned]
        if mesh.dm.comm.size > 1:
            key = (id(mesh.dm), base.field_id)
            if key not in self._subdm_cache:
                self._subdm_cache[key] = mesh.dm.createSubDM(base.field_id)
            subdm = self._subdm_cache[key][1]
            subdm.localToGlobal(lvec, base._gvec, addv=False)
            subdm.globalToLocal(base._gvec, lvec, addv=False)
        base._increment()
        mesh._stale_lvec = True
        for obj in (base, variable):
            if hasattr(obj, "_on_data_changed"):
                obj._on_data_changed()
                break

    # Quagmire's own derived fields (mask, nodal area, drainage area, slope) are only
    # written here, so their graph arrays can be reused until the variable changes
    def _remember_graph_values(self, variable, graph_values):
        if any(variable is v for v in self._derived_fields()):
            # graph_values are synced by every caller (ghosts filled)
            self._graph_cache[id(variable)] = (self._state_of(variable), np.array(graph_values, copy=True))

    def _cached_graph_values(self, variable):
        for name, var in (("upstream_area", self._upstream_area_var), ("slope", self._slope_var)):
            if variable is var and name in self._pending:
                if name == "slope" and self.slope_method == "projection":
                    self._flush(name)          # a solve: write it, then read it below
                    return None
                return self._pending_values(name).copy()
        entry = self._graph_cache.get(id(variable))
        if entry is None or not any(variable is v for v in self._derived_fields()):
            return None
        state, values = entry
        if state is None or state != self._state_of(variable):
            return None
        return values.copy()

    @staticmethod
    def _state_of(variable):
        """underworld3's modification counter of a variable (None if it has none)."""
        return getattr(getattr(variable, "_base_var", variable), "_state", None)

    def _derived_fields(self):
        return (self.mask, self.nodal_area, self._upstream_area_var, self._slope_var)

    # ------------------------------------------------------- lazy fields

    @property
    def upstream_area(self):
        """Drainage area, the upstream integral of 1 (MeshVariable, written on access)."""
        self._flush("upstream_area")
        return self._upstream_area_var

    @property
    def slope(self):
        r""":math:`|\nabla h|` (MeshVariable), computed on access after a topography change."""
        self._flush("slope")
        return self._slope_var

    def refresh_fields(self):
        """Write every field that is filled on access (``upstream_area``, ``slope``) now.

        Needed only before code that reads these MeshVariables without going
        through the attributes, e.g. a checkpoint of ``mesh.vars``. Collective.
        """
        for name in list(self._pending):
            self._flush(name)

    def _pending_values(self, name):
        """Graph array of a field that is filled on access (computes the nodal slope once)."""
        if name == "slope" and self._pending.get("slope") is None and self.slope_method == "nodal":
            self._pending["slope"] = np.linalg.norm(self._graph.gradient(self._height), axis=1)
        return self._pending[name]

    def _flush(self, name):
        if name not in self._pending:
            return
        t = perf_counter()
        if name == "slope" and self.slope_method == "projection":
            del self._pending[name]
            self._slope_solver.solve()
            # The L2 projection of |grad h| can undershoot below zero near kinks.
            self._slope_var.array[:, 0, 0] = np.maximum(np.asarray(self._slope_var.array[:, 0, 0]), 0.0)
        else:
            values = self._pending_values(name)
            del self._pending[name]
            self._write_variable(self._upstream_area_var if name == "upstream_area" else self._slope_var, values)
        self._report(name, t)

    def _output_variable(self, name, output):
        if output is not None:
            return output
        return uw.discretisation.MeshVariable(name, self._mesh, 1, degree=1)

    def _global_mean(self, graph_values):
        self.lvec.setArray(graph_values)
        self.dm.localToGlobal(self.lvec, self.gvec)
        return self.gvec.sum() / self.gvec.getSize()

    def _global_max(self, graph_values):
        self.lvec.setArray(graph_values)
        self.dm.localToGlobal(self.lvec, self.gvec)
        return self.gvec.max()[1]

    def _var_indices(self, graph_nodes):
        """Local dofs of mesh variables for owned graph nodes."""
        lookup = np.full(self.npoints, -1, dtype=np.int64)
        lookup[self._owned] = self._var_index
        return lookup[np.asarray(graph_nodes, dtype=np.int64)]

    def _report(self, what, t):
        self.timings[what] = perf_counter() - t
        if self.verbose:
            uw.pprint(f"{what}: {self.timings[what]:.3g}s")

    # ------------------------------------------------------------- topography

    @property
    def downhill_neighbours(self):
        """Number of lowest neighbours that share each node's flux."""
        return self._downhill_neighbours

    @downhill_neighbours.setter
    def downhill_neighbours(self, value):
        self._downhill_neighbours = int(value)
        if self.downhillMat is not None:
            self._rebuild_flow_routing()

    @contextmanager
    def deform_topography(self):
        """Change ``topography`` and rebuild the flow network on exit.

        Examples
        --------
        >>> with sp.deform_topography():
        ...     sp.topography.array[:, 0, 0] = new_heights
        >>> with sp.deform_topography():
        ...     diffusion.solve(timestep=dt)     # a solver acting on sp.topography
        """
        yield self.topography
        self._rebuild_flow_routing()

    def diffuse(self, solver, timestep):
        """One step of a diffusion solver acting on ``topography``, then rebuild the flow network.

        ``solver`` is an :class:`underworld3.systems.Diffusion` whose unknown is
        ``self.topography`` (hillslope creep). underworld3's time-dependent
        solvers keep their own history of the unknown (``DuDt``, ``DFDt``) and
        update it only after their own solves, so a change made to the
        topography in between (erosion, deposition, uplift, pit filling) would
        be ignored, and overwritten, by the next ``solver.solve``. This resets
        the history to the current topography first.

        Examples
        --------
        >>> transport.solve(timestep=dt)       # changes sp.topography
        >>> sp.diffuse(hillslope, dt)          # creep acts on the eroded surface
        """
        # TODO(BUG): report upstream -- SNES_Diffusion.solve starts from the
        # history it stored after its previous solve, not from the current
        # values of its unknown; external updates are silently discarded.
        #
        # The external change is added to every stored level (of the unknown
        # and of its flux), not used to overwrite them: a higher-order scheme
        # (order=2, BDF2) needs the older levels, and the change between
        # solves is a jump in the field, not part of its time derivative.
        # For a linear flux the shifted flux history is exact. Overwriting all
        # levels (initialise_history) would reduce BDF2 to a stalled first-
        # order scheme (examples/2_Benchmarks_Analytic/B4).
        for history in (solver.DuDt, solver.DFDt):
            if history is None:
                continue
            stored = all(hasattr(level, "data") for level in history.psi_star)
            if not stored or not getattr(history, "_history_initialised", False):
                # symbolic history (e.g. the flux of SNES_Diffusion) holds expressions of the
                # live unknown, not values: there is nothing to shift
                history.initialise_history()
                continue
            previous = np.array(history.psi_star[0].data, copy=True)
            history.update_history_fn()                       # psi_star[0] <- current field / flux
            change = np.asarray(history.psi_star[0].data) - previous
            for level in range(1, len(history.psi_star)):
                history.psi_star[level].data[...] += change
        with self.deform_topography():
            solver.solve(timestep=timestep)

    def set_outflow_mask(self, fn):
        """Make nodes outflow sinks: water that reaches them leaves the network (collective).

        For water bodies inside the surface, such as a lagoon or a lake: rivers end
        at their shore, and the water body is not a pit to be filled. ``fn`` is
        anything :meth:`set_topography` takes (a P1 MeshVariable, an expression, a
        number, or an array over the rows of ``topography``); nodes where it is
        above 0.5 become sinks, like the sea below ``base_level``. They also count
        as outflow nodes (``mask`` is 0 there, so there is no erosion). Passing an
        all-zero field removes the sinks.

        Examples
        --------
        >>> inside = lagoon_polygon.contains_points(sp.topography.coords)   # e.g. matplotlib.path.Path
        >>> sp.set_outflow_mask(inside.astype(float))
        """
        sinks = self._graph_values(fn) > 0.5
        self._sink_mask = self._sync(sinks.astype(float)) > 0.5
        self._boundary_mask = self._edge_mask & ~self._sink_mask
        self.bmask = self._boundary_mask.copy()
        if self.base_level is not None and getattr(self, "_height", None) is not None:
            self.bmask &= self._height > self.base_level
        self._write_variable(self.mask, self.bmask.astype(float))
        if self.downhillMat is not None:
            self._rebuild_flow_routing()

    def update_geometry(self):
        """Re-read the node positions after the mesh has moved, then rebuild the network (collective).

        For a surface that moves with the material (a Lagrangian surface): move
        the mesh vertices, keeping the values of the variables at their nodes,
        then call this. The node graph (which node neighbours which) is kept;
        the neighbour distances, the nodal areas, the smoothing weights and the
        flow network are recomputed for the new positions.

        Examples
        --------
        >>> for var in mesh.vars.values():                 # values ride with their nodes
        ...     var.remesh_policy = uw.discretisation.remesh.RemeshPolicy.CARRY
        >>> mesh.deform(mesh.X.coords + dt * velocity_at_vertices)
        >>> sp.update_geometry()
        """
        mesh_coords = np.asarray(to_model(self._mesh.X.coords), dtype=float)   # model units
        on_rank = self._graph.mesh_vertex >= 0
        coords = np.zeros_like(self._graph.coords)
        for d in range(coords.shape[1]):
            column = np.zeros(self.npoints)
            column[on_rank] = mesh_coords[self._graph.mesh_vertex[on_rank], d]
            coords[:, d] = self._sync(column)          # overlap vertices from their owners
        graph = self._graph
        graph.coords = coords
        graph._lumped_area = None
        graph._triangle_geometry = None
        graph._source_version = self._mesh._mesh_version
        self.coords = coords
        # the tie key only orders exact ties; keep it so the network does not flicker as nodes move
        self._nb_distance = np.linalg.norm(self.coords[self._nb_safe] - self.coords[:, None, :], axis=2)
        self.area = graph.lumped_area
        self._build_rbf_weights()
        self._write_variable(self.nodal_area, self.area)
        self._rebuild_flow_routing()

    def set_topography(self, fn):
        """Set ``topography`` from an expression, MeshVariable or nodal array and rebuild."""
        values = self._graph_values(fn)
        with self.deform_topography():
            self._write_variable(self.topography, values)

    @property
    def simplices(self):
        """Cell-vertex table in the local dof numbering of the P1 mesh variables.

        Use it with ``sp.topography.coords`` for plotting, e.g.
        ``plt.tripcolor(x, y, sp.simplices, sp.topography.array[:, 0, 0])``.
        """
        return mesh_topology(self._mesh).cells

    def node_neighbours(self, node):
        """Edge neighbours of a node, both as local dofs of the P1 mesh variables."""
        lookup = np.full(self.topography.coords_nd.shape[0], -1, dtype=np.int64)
        lookup[self._var_index] = self._owned
        graph_node = lookup[node]
        if graph_node < 0:
            raise ValueError(f"Node {node} is not owned by this rank")
        count = self.natural_neighbours_count[graph_node]
        return self._var_indices(self.natural_neighbours[graph_node, 1:count])

    def _rebuild_flow_routing(self, height=None):
        """Rebuild the flow network after a height change.

        ``height``: the synced graph-local heights when the caller already has
        them (:meth:`_set_height`); otherwise they are read from ``topography``.
        """
        t = perf_counter()
        self._height = self._graph_values(self.topography) if height is None else height
        if self.base_level is not None:
            bmask = self._boundary_mask & (self._height > self.base_level)
            changed = not np.array_equal(bmask, self.bmask)
            if self.dm.getComm().tompi4py().allreduce(changed, op=MPI.LOR):
                self.bmask = bmask
                self._write_variable(self.mask, self.bmask.astype(float))
        self._build_downhill_matrix()
        self._network_version += 1
        self._cached_points = {}
        self._report("downhill matrices", t)        # receivers + matrices (+ the mask)

        t = perf_counter()
        self._pending["upstream_area"] = self.cumulative_flow(self.area, warm_start="upstream_area")
        self._report("upstream area", t)
        # the slope is computed when it is first needed (``slope`` / a model asks for it)
        self._pending["slope"] = None

    # -------------------------------------------------------- downhill matrix

    def _adjacency_matrix_template(self, nnz=(1, 1)):
        matrix = PETSc.Mat().create(comm=self.dm.comm)
        matrix.setType("aij")
        matrix.setSizes(self.sizes)
        matrix.setLGMap(self.lgmap_row, self.lgmap_col)
        matrix.setFromOptions()
        matrix.setPreallocationNNZ(nnz)
        return matrix

    def _build_down_neighbour_arrays(self):
        """The 1st..N-th steepest (or lowest) neighbour of each node (the node itself if it is lower).

        Each neighbour is the best remaining one of a row: a vectorised ``argmax``
        over the (cached) slopes towards the neighbours, ties broken by the
        coordinate key. N passes replace a full ``lexsort`` of every row and give
        the same receivers.
        """
        nodes = np.arange(self.npoints)
        valid = self.natural_neighbours_mask
        # With least-cost depression routing, the receivers outside depressions are chosen on
        # the water level (the height, raised to the spill level inside depressions), and the
        # nodes in depressions and on flats drain along the least-cost paths (below).
        route_height = self._height
        if self.depression_routing == "least_cost":
            self.water_level, route = self._least_cost_routing()
            route_height = self.water_level
        if self.neighbour_rule == "slope":
            # steepest descent: the slope towards each neighbour (height drop / distance);
            # the node itself (column 0) has slope 0
            distance = self._nb_distance
            drop = route_height[:, None] - route_height[self._nb_safe]
            key = np.where(distance > 0.0, drop / np.where(distance > 0.0, distance, 1.0), 0.0)
        else:
            # Quagmire's rule: the lowest neighbours
            key = -route_height[self._nb_safe]
        key[~valid] = -np.inf

        picks = []
        for _ in range(self._downhill_neighbours):
            best = key.max(axis=1)
            column = np.where(key == best[:, None], self._nb_tie, np.inf).argmin(axis=1)
            picks.append(column)
            key[nodes, column] = -np.inf

        # If the node itself is among its n best, it has fewer than n downhill
        # directions and the extra weight goes back to the steepest one.
        index1 = self.natural_neighbours[nodes, picks[0]]
        self.down_neighbour = {1: index1.astype(PETSc.IntType)}
        self._down_column = {1: picks[0]}
        failed = picks[0] == 0
        for n in range(2, self._downhill_neighbours + 1):
            column = picks[n - 1]
            failed = failed | (column == 0)
            index_n = np.where(failed, index1, self.natural_neighbours[nodes, column])
            self.down_neighbour[n] = index_n.astype(PETSc.IntType)
            self._down_column[n] = np.where(failed, picks[0], column)

        # In a depression (water level above the ground) or on a flat (no lower neighbour),
        # a node drains along the route found by the least-cost search: the node it was
        # reached from (the lowest path of the original surface to the spill point, so
        # through the bed of the creek, not straight across a filled surface), or, on ground
        # that is exactly flat, down the flat's gradients (Barnes et al. 2014).
        if self.depression_routing == "least_cost":
            match = self.natural_neighbours == route[:, None]
            ponded = (route >= 0) & match.any(axis=1) & (route != nodes) & self.bmask
            column = match.argmax(axis=1)
            for n in self.down_neighbour:
                self.down_neighbour[n][ponded] = route[ponded]
                self._down_column[n][ponded] = column[ponded]
            self.depression_nodes = (self.water_level > self._height) & self.bmask

        # Below base level the water has reached the sea, and water reaching an outflow mask
        # (a lagoon, a lake) has left the network: those nodes are sinks.
        sinks = self._sink_mask.copy()
        if self.base_level is not None:
            sinks |= self._height <= self.base_level
        if sinks.any():
            for n in self.down_neighbour:
                self.down_neighbour[n][sinks] = nodes[sinks]
                self._down_column[n][sinks] = 0

    def _least_cost_routing(self):
        """Water level and route of every node (graph arrays; collective).

        A priority flood from the outflow nodes (outflow boundaries, the outflow mask
        and the sea below ``base_level``): the r.watershed / Ehlschlaeger (1989)
        search, keyed by the filled level of priority-flood (Barnes et al. 2014) and,
        at equal level, by the original height. A node's parent is the node from
        which it was reached; its water level is the higher of its height and its
        parent's level. Inside a depression the search goes down the lowest cells
        first, so the path from any node to the spill point follows the lowest route
        of the original surface.

        Returns the water level and, for the nodes in depressions or on flats, the
        node they drain to (-1 elsewhere: those keep steepest descent). With
        ``flat_routing="gradients"`` the nodes of ground that is exactly flat (equal
        heights, within ``flat_tolerance``) drain down the flat's gradients instead of
        to their parent: towards the flat's outlets and away from the higher ground
        around it (Garbrecht & Martz 1997; Barnes, Lehman & Mulla 2014), so flow
        gathers along the middle of the flat.

        The search is serial: in parallel the graph is gathered on rank 0 and the
        result scattered back.
        """
        t = perf_counter()
        seeds = self._outflow_seeds()
        graph = self._gathered_graph(self._height, seeds.astype(float))
        if graph is not None:
            neighbours, coords, (h, seed) = graph
            seed = seed > 0.5
            level, parent = _priority_flood(h, seed, neighbours, _position_key(coords))
            route = _ponded_routes(h, level, parent, seed, neighbours, coords,
                                   self.flat_routing == "gradients", self.flat_tolerance)
            result = (level, route)
        else:
            result = None
        level, route = self.dm.comm.tompi4py().bcast(result, root=0)
        global_id = self._global_id
        self._report("least-cost depression routing", t)
        return level[global_id], self._local_index(route[global_id])

    def breach_depressions(self, max_depth=None, max_length=None):
        """Cut a channel out of each pit through the cheapest part of its rim (collective).

        Least-cost breaching (Lindsay 2016): from each pit, the cheapest path to
        lower ground or to an outflow node, where entering a node costs its height
        above the pit times the edge length (the volume of a cut of unit width).
        The path is then lowered to a steady fall from the pit to where it reaches
        lower ground. A road or rail embankment across a valley, which the DEM shows
        without its culvert, is cut where the valley crosses it, and the water
        ponded behind it drains along the valley instead of filling up to the
        embankment's lowest point.

        Pits are taken lowest first, each on the heights left by the cuts before it.

        Parameters
        ----------
        max_depth : float or quantity, optional
            Largest cut (model units, or a length such as ``uw.quantity(3, "m")``): a pit
            that needs a deeper cut is left alone.
        max_length : float or quantity, optional
            Longest cut (the length of the path above the pit's height): a pit that
            needs a longer one is left alone. With both limits, only narrow, low
            barriers (embankments, LiDAR artefacts) are cut; real depressions are
            left for ``depression_routing`` or a fill.

        Returns
        -------
        dict
            ``breached`` and ``left`` (numbers of pits), ``largest_cut`` (height units)
            and ``lowered`` (number of nodes lowered).
        """
        t = perf_counter()
        max_depth = np.inf if max_depth is None else float(to_model(max_depth, "m"))
        max_length = np.inf if max_length is None else float(to_model(max_length, "m"))
        seeds = self._outflow_seeds()
        graph = self._gathered_graph(self._height, seeds.astype(float))
        if graph is not None:
            neighbours, coords, (h, seed) = graph
            new_h, report = _breach(h, seed > 0.5, neighbours, coords, max_depth, max_length)
            result = (new_h, report)
        else:
            result = None
        new_h, report = self.dm.comm.tompi4py().bcast(result, root=0)
        self._set_height(new_h[self._global_id])
        self._report("breaching", t)
        return report

    def _outflow_seeds(self):
        """Nodes where water leaves (graph array): outflow boundaries, the outflow mask, the sea."""
        seeds = ~self.bmask | self._sink_mask
        if self.base_level is not None:
            seeds = seeds | (self._height <= self.base_level)
        return seeds

    @property
    def _global_id(self):
        return np.asarray(self.lgmap_col.indices, dtype=np.int64)

    def _local_index(self, global_ids):
        """Graph-local index of each global node id (-1 where it is not in this rank's graph)."""
        global_id = self._global_id
        order = np.argsort(global_id)
        ids = np.asarray(global_ids, dtype=np.int64)
        where = np.clip(np.searchsorted(global_id[order], ids), 0, max(order.size - 1, 0))
        local = order[where] if order.size else np.zeros_like(ids)
        return np.where((ids >= 0) & (global_id[local] == ids), local, -1)

    def _gathered_graph(self, *fields):
        """The whole node graph on rank 0, by global node id (collective; ``None`` elsewhere).

        Returns ``(neighbours, coords, fields)``: each node's neighbours (global ids,
        -1 padded), its coordinates, and each of ``fields`` (graph-local arrays).
        """
        comm = self.dm.comm.tompi4py()
        global_id = self._global_id
        owned = self._owned
        neighbours = np.where(self.natural_neighbours_mask, global_id[self._nb_safe], -1)[:, 1:]
        parts = comm.gather((global_id[owned], neighbours[owned], self.coords[owned],
                             [np.asarray(f)[owned] for f in fields]), root=0)
        if comm.rank != 0:
            return None
        n = int(max((p[0].max() for p in parts if p[0].size), default=-1)) + 1
        width = max(p[1].shape[1] for p in parts)
        table = np.full((n, width), -1, dtype=np.int64)
        coords = np.zeros((n, self.coords.shape[1]))
        values = [np.zeros(n) for _ in fields]
        for gid, nb, xyz, vals in parts:
            table[gid, :nb.shape[1]] = nb
            coords[gid] = xyz
            for target, v in zip(values, vals):
                target[gid] = v
        return table, coords, values

    def _down_distance(self, k):
        """Distance from each node to its (k+1)-th receiver (0 at sinks)."""
        return self._nb_distance[np.arange(self.npoints), self._down_column[k + 1]]

    def _build_downhill_matrix(self):
        """Receivers, routing weights and the downhill matrix of the current heights."""
        t = perf_counter()
        self._build_down_neighbour_arrays()
        self._report("receivers", t)
        t = perf_counter()
        N = self._downhill_neighbours
        nodes = np.arange(self.npoints)

        weights = np.empty((N, self.npoints))
        for k in range(N):
            down = self.down_neighbour[k + 1]
            slope = np.abs(self._height - self._height[down] + 1.0e-10) / (1.0e-10 + self._down_distance(k))
            weights[k] = np.sqrt(slope)
        weights /= weights.sum(axis=0)
        # fraction of each node's flux sent to down_neighbour[k + 1] (graph-local)
        self.down_weights = weights.copy()

        receivers = np.stack([self.down_neighbour[k + 1] for k in range(N)])
        values = np.where(receivers != nodes, weights, 0.0)
        same = self._receivers is not None and self._receivers.shape == receivers.shape \
            and np.array_equal(self._receivers, receivers)
        same = bool(self.dm.getComm().tompi4py().allreduce(same, op=MPI.LAND))
        self._assemble_network(receivers, values, reuse=same)
        self._receivers = receivers
        self._levels_receivers_same = same
        self.flow_stats["pattern_reused"] = self.flow_stats.get("pattern_reused", 0) + int(same)
        self._report("matrices", t)

    def _assemble_network(self, receivers, values, reuse):
        r"""Assemble :math:`\mathbf D^T` and :math:`\mathbf I - \mathbf D^T` from CSR, then :math:`\mathbf D`.

        Row :math:`i` of :math:`\mathbf D^T` holds node :math:`i`'s receivers and
        weights (``N`` entries, explicit zeros at sinks), so both matrices are
        one ``MatSetValuesLocalCSR`` each, and the downhill matrix is one
        transpose. When the receivers are those of the previous network the
        nonzero pattern is unchanged: the values are overwritten in place and the
        transpose reuses its matrix.
        """
        N, n = receivers.shape
        cols = np.ascontiguousarray(receivers.T, dtype=PETSc.IntType).ravel()
        vals = np.ascontiguousarray(values.T).ravel()
        indptr = np.arange(0, n * N + 1, N, dtype=PETSc.IntType)
        nodes = np.arange(n, dtype=PETSc.IntType)
        cols_i = np.column_stack((nodes, receivers.T)).astype(PETSc.IntType).ravel()
        vals_i = np.column_stack((np.ones(n), -values.T)).ravel()
        indptr_i = np.arange(0, n * (N + 1) + 1, N + 1, dtype=PETSc.IntType)
        add = PETSc.InsertMode.ADD_VALUES      # repeated receivers (fewer than N downhill directions) add up

        if reuse and self._U is not None:
            for matrix, (ip, c, v) in ((self._U, (indptr, cols, vals)), (self._IU, (indptr_i, cols_i, vals_i))):
                matrix.zeroEntries()
                matrix.setValuesLocalCSR(ip, c, v, addv=add)
                matrix.assemble()
            self._U.transpose(out=self.downhillMat)
            return

        for name in ("_U", "_IU", "downhillMat"):
            matrix = getattr(self, name, None)
            if matrix is not None:
                matrix.destroy()
        self._U = self._adjacency_matrix_template(nnz=(N, N))
        self._U.setValuesLocalCSR(indptr, cols, vals, addv=add)
        self._U.assemble()
        self._IU = self._adjacency_matrix_template(nnz=(N + 1, N))
        self._IU.setValuesLocalCSR(indptr_i, cols_i, vals_i, addv=add)
        self._IU.assemble()
        self.downhillMat = self._U.transpose(PETSc.Mat())      # a new matrix (no argument: in place)
        self._flow_ops = {}                     # the downhill operator is rebuilt from _IU on demand
        for ksp in self._flow_ksp.values():
            ksp.reset()

    def _uphill_matrix(self):
        """Steepest-descent tree, upwards: row i picks the value of node i's first receiver."""
        if self._downhill_neighbours == 1:
            return self._U                      # weights are 1 with one receiver
        if self._uphill1_version != self._network_version:
            if self._uphill1 is not None:
                self._uphill1.destroy()
            nodes = np.arange(self.npoints, dtype=PETSc.IntType)
            down = self.down_neighbour[1]
            matrix = self._adjacency_matrix_template()
            matrix.setValuesLocalCSR(np.arange(self.npoints + 1, dtype=PETSc.IntType), down,
                                     np.where(down != nodes, 1.0, 0.0))
            matrix.assemble()
            self._uphill1, self._uphill1_version = matrix, self._network_version
        return self._uphill1

    def _flow_levels(self):
        """This rank's block of the flow graph in topological order, and its edge weights."""
        if self._levels_version != self._network_version:
            receivers = [self.down_neighbour[k + 1] for k in range(self._downhill_neighbours)]
            if self._levels is None or not getattr(self, "_levels_receivers_same", False):
                self._levels = FlowLevels(receivers, self._owned_mask)
            self._level_weights = self._levels.weights(self.down_weights)
            self._levels_version = self._network_version
        return self._levels, self._level_weights

    @property
    def low_points(self):
        """Interior local minima (graph-local nodes owned by this rank) of the current network."""
        if "low" not in self._cached_points:
            self._cached_points["low"] = self._low_points()
        return self._cached_points["low"]

    @property
    def outflow_points(self):
        """Outflow nodes (graph-local, owned) of the current network."""
        if "outflow" not in self._cached_points:
            self._cached_points["outflow"] = self._outflow_points()
        return self._cached_points["outflow"]

    # ------------------------------------------------------ upstream integrals

    def cumulative_flow(self, vector, uphill=False, maximum_its=None, verbose=False,
                        return_iterations=False, warm_start=None, method=None):
        r"""Accumulate a graph-local array downhill: :math:`\mathbf a = (\mathbf I - \mathbf D)^{-1}\mathbf v
        = \sum_{n \ge 0} \mathbf{D}^n \mathbf{v}`.

        This is the low-level Quagmire operator on graph-local arrays (``sp.area``,
        ``sp.npoints`` long). Most models use :meth:`upstream_integral`, which takes
        fields and returns a MeshVariable.

        Parameters
        ----------
        uphill : bool
            Accumulate up the network instead (:math:`\mathbf D^T`).
        maximum_its : int, optional
            Iteration cap (cascade: mat-vecs; KSP: solver iterations).
        return_iterations : bool
            Also return the number of iterations: the cascade's mat-vecs (the
            length of the longest flow path, in ``downhillMat`` hops), or the
            preconditioned solver's iterations.
        warm_start : str, optional
            KSP only: a key under which the result is kept; the next call with
            the same key starts from it (IDA's initial guess for repeated
            solves, e.g. ``"upstream_area"`` after each topography change).
        method : {"ksp", "cascade"}, optional
            Overrides ``flow_solver`` for this call.
        """
        if self.downhillMat is None:
            raise RuntimeError("Set the topography (set_topography / deform_topography) first")
        method = method or self.flow_solver
        if method == "ksp":
            result = self._cumulative_flow_ksp(vector, uphill=uphill, maximum_its=maximum_its,
                                               warm_start=warm_start)
            if result is not None:
                niter, flow = result
                return (flow, niter) if return_iterations else flow
            self.flow_stats["fallbacks"] += 1
            if verbose:
                uw.pprint("cumulative_flow: KSP did not converge, using the cascade")
        niter, flow = self._cumulative_flow_verbose(vector, uphill=uphill,
                                                     maximum_its=maximum_its, verbose=verbose)
        if return_iterations:
            return flow, niter
        return flow

    def _flow_operator(self, uphill):
        """I - D^T is assembled with the network; I - D is its transpose, made on first use."""
        if uphill:
            return self._IU
        op = self._flow_ops.get(False)
        if op is None:
            op = self._IU.transpose(PETSc.Mat())
            self._flow_ops[False] = op
            self._ops_version = self._network_version
        elif self._ops_version != self._network_version:
            self._IU.transpose(out=op)          # same pattern: values only
            self._ops_version = self._network_version
        return op

    def _flow_solver(self, uphill):
        if uphill not in self._flow_ksp:
            ksp = PETSc.KSP().create(comm=self.dm.getComm())
            ksp.setOptionsPrefix("quagmire3_flow_" if not uphill else "quagmire3_flow_up_")
            ksp.setType(PETSc.KSP.Type.RICHARDSON)
            pc = ksp.getPC()
            if self.flow_pc_in_use == "topological":
                # block Jacobi with exact block solves in flow order (hybrid IDA, TopologicalBlockPC)
                pc.setType(PETSc.PC.Type.PYTHON)
                pc.setPythonContext(TopologicalBlockPC(self, uphill=uphill))
            else:
                pc.setType(PETSc.PC.Type.BJACOBI)     # sub-blocks: ILU(0), the PETSc default
            ksp.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED)
            ksp.setTolerances(rtol=1.0e-12, atol=0.0, max_it=10000)
            ksp.setFromOptions()
            self._flow_ksp[uphill] = ksp
        return self._flow_ksp[uphill]

    def _cumulative_flow_ksp(self, vector, uphill=False, maximum_its=None, warm_start=None):
        """IDA-style solve of (I - D) a = v; returns (iterations, local array) or None if it fails."""
        op = self._flow_operator(uphill)
        ksp = self._flow_solver(uphill)
        ksp.setOperators(op)
        if maximum_its:
            ksp.setTolerances(max_it=int(maximum_its))

        rhs, solution = self._DX0, self._DX1
        self.lvec.setArray(vector)
        self.dm.localToGlobal(self.lvec, rhs, addv=PETSc.InsertMode.INSERT_VALUES)
        if rhs.norm(PETSc.NormType.INFINITY) == 0.0:
            solution.set(0.0)
            self.dm.globalToLocal(solution, self.lvec)
            return 0, self.lvec.array.copy()

        key = (warm_start, uphill) if (warm_start is not None and self.flow_warm_start) else None
        guess = self._flow_guess.get(key) if key is not None else None
        usable = guess is not None and guess.getSize() == solution.getSize()
        # every rank must take the same branch (a nonzero guess adds a collective mat-vec)
        usable = bool(self.dm.getComm().tompi4py().allreduce(usable, op=MPI.LAND))
        if usable:
            guess.copy(solution)
            ksp.setInitialGuessNonzero(True)
        else:
            solution.set(0.0)
            ksp.setInitialGuessNonzero(False)

        ksp.solve(rhs, solution)
        its = ksp.getIterationNumber()
        if ksp.getConvergedReason() <= 0:
            return None
        self.flow_stats["solves"] += 1
        self.flow_stats["iterations"] += its
        if key is not None:
            if key not in self._flow_guess:
                self._flow_guess[key] = solution.duplicate()
            solution.copy(self._flow_guess[key])
        self.dm.globalToLocal(solution, self.lvec)
        return its, self.lvec.array.copy()

    def _cumulative_flow_verbose(self, vector, uphill=False, maximum_its=None, verbose=False):
        """Quagmire's cascade: sum D^n v, one mat-vec per hop until the flux in transit vanishes."""
        if self.downhillMat is None:
            raise RuntimeError("Set the topography (set_topography / deform_topography) first")
        maximum_its = maximum_its or np.iinfo(np.int64).max

        matrix = self._U if uphill else self.downhillMat           # D^T is kept with D
        DX0, DX1, dDX = self._DX0, self._DX1, self._dDX

        self.lvec.setArray(vector)
        self.dm.localToGlobal(self.lvec, DX0, addv=PETSc.InsertMode.INSERT_VALUES)
        DX1.setArray(DX0)

        # Each pass moves the flux one more edge downhill; the cascade has
        # converged when the flux still in transit is negligible.
        tolerance = 1.0e-8 * DX1.max()[1]
        niter = 0
        converged = False
        while not converged and niter < maximum_its:
            dDX.setArray(DX1)
            matrix.mult(DX1, self.gvec)
            DX1.setArray(self.gvec)
            DX1.assemble()
            DX0 += DX1

            dDX.axpy(-1.0, DX1)
            dDX.abs()
            max_dDX = dDX.max()[1]
            converged = max_dDX <= tolerance
            if verbose and niter % 10 == 0:
                uw.pprint(f"{niter}: max delta - {max_dDX}")
            niter += 1

        self.dm.globalToLocal(DX0, self.lvec)
        return niter, self.lvec.array.copy()

    def upstream_integral(self, fn, name="upstream_integral", output=None, warm_start=None):
        r"""Upstream integral :math:`\int_{\mathrm{up}} f\, dA` of a field.

        Parameters
        ----------
        fn : sympy expression, MeshVariable, number or nodal array
            The integrand :math:`f`, for example rainfall.
        name : str
            Name of the MeshVariable created for the result.
        output : MeshVariable, optional
            P1 scalar variable to write the result into instead.
        warm_start : str, optional
            Key for the KSP initial guess (see :meth:`cumulative_flow`); by
            default the name of the output variable.

        Returns
        -------
        MeshVariable
            The integral at every node; use ``.sym[0]`` in expressions.
        """
        output = self._output_variable(name, output)
        key = warm_start if warm_start is not None else f"integral:{output.clean_name if hasattr(output, 'clean_name') else output.name}"
        values = self.cumulative_flow(self._graph_values(fn) * self.area, warm_start=key)
        self._write_variable(output, values)
        return output

    # --------------------------------------------------------------- smoothing

    def _downhill_smoothing(self, data, its, centre_weight=0.75):
        norm = self.gvec.duplicate()
        smooth = self.gvec.duplicate()
        self.gvec.set(1.0)
        self.downhillMat.mult(self.gvec, norm)
        keep = np.where(norm.array == 0.0, 1.0, centre_weight)

        self.lvec.setArray(data)
        self.dm.localToGlobal(self.lvec, smooth)
        for _ in range(its):
            self.downhillMat.mult(smooth, self.gvec)
            smooth.setArray((1.0 - centre_weight) * self.gvec.array + smooth.array * keep)

        self.dm.globalToLocal(smooth, self.lvec)
        norm.destroy()
        smooth.destroy()
        return self.lvec.array.copy()

    def _uphill_smoothing(self, data, its, centre_weight=0.75):
        norm = self.gvec.duplicate()
        smooth = self.gvec.duplicate()
        self.gvec.set(1.0)
        self.downhillMat.multTranspose(self.gvec, norm)
        no_upstream = norm.array == 0.0
        inverse_norm = np.where(no_upstream, 0.0, 1.0 / np.where(no_upstream, 1.0, norm.array))
        keep = np.where(no_upstream, 1.0, centre_weight)

        self.lvec.setArray(data)
        self.dm.localToGlobal(self.lvec, smooth)
        for _ in range(its):
            self.downhillMat.multTranspose(smooth, self.gvec)
            smooth.setArray((1.0 - centre_weight) * self.gvec.array * inverse_norm + smooth.array * keep)

        self.dm.globalToLocal(smooth, self.lvec)
        smoothed = self.lvec.array.copy()
        norm.destroy()
        smooth.destroy()

        # Uphill averaging overshoots; restore the global mean of the input.
        return smoothed * self._global_mean(data) / self._global_mean(smoothed)

    def _streamwise_smoothing(self, data, its, centre_weight=0.75):
        """Average of the downhill and uphill smoothings.

        Downstream and upstream averaging bracket the data (under and over), so
        their mean is a smooth field close to the original mean.
        """
        return 0.5 * (self._downhill_smoothing(data, its, centre_weight)
                      + self._uphill_smoothing(data, its, centre_weight))

    def downhill_smoothing(self, fn, its=1, centre_weight=0.75, name="downhill_smooth", output=None):
        """Smooth a field along the downhill flow paths. Returns a MeshVariable."""
        output = self._output_variable(name, output)
        self._write_variable(output, self._downhill_smoothing(self._graph_values(fn), its, centre_weight))
        return output

    def uphill_smoothing(self, fn, its=1, centre_weight=0.75, name="uphill_smooth", output=None):
        """Smooth a field along the uphill flow paths (mean preserving). Returns a MeshVariable."""
        output = self._output_variable(name, output)
        self._write_variable(output, self._uphill_smoothing(self._graph_values(fn), its, centre_weight))
        return output

    def streamwise_smoothing(self, fn, its=1, centre_weight=0.75, name="streamwise_smooth", output=None):
        """Smooth a field along the flow paths, up and down. Returns a MeshVariable."""
        output = self._output_variable(name, output)
        self._write_variable(output, self._streamwise_smoothing(self._graph_values(fn), its, centre_weight))
        return output

    def _build_rbf_weights(self, size=25):
        r"""Gaussian smoothing weights over the ``size`` nearest nodes.

        .. math:: w_{ij} = \frac{e^{-(r_{ij}/\delta)^2}}{\sum_j e^{-(r_{ij}/\delta)^2}}

        with :math:`\delta` the mean distance to the nearest node (``self.delta``).
        """
        size = min(size, self.npoints)
        tree = uw.kdtree.KDTree(np.ascontiguousarray(self.coords))
        distance, cloud = tree.query(self.coords, k=size, sqr_dists=False)
        self.neighbour_cloud = np.asarray(cloud).reshape(self.npoints, size)
        self.neighbour_cloud_distances = np.asarray(distance).reshape(self.npoints, size)
        self.delta = self._global_mean(self.neighbour_cloud_distances[:, 1])
        self.gaussian_dist_w = self._rbf_weights(self.delta)

    def _rbf_weights(self, delta):
        weights = np.exp(-((self.neighbour_cloud_distances / delta) ** 2))
        return weights / weights.sum(axis=1).reshape(-1, 1)

    def _rbf_smoother(self, vector, iterations=1, delta=None):
        weights = self.gaussian_dist_w if delta is None else self._rbf_weights(delta)
        vector = self._sync(vector)
        for _ in range(iterations):
            vector = self._sync((vector[self.neighbour_cloud] * weights).sum(axis=1))
        return vector

    def _local_area_smoothing(self, data, its=1, centre_weight=0.75):
        smooth = data.copy()
        for _ in range(its):
            smooth = centre_weight * smooth + (1.0 - centre_weight) * self._rbf_smoother(smooth)
        return smooth

    def rbf_smoothing(self, fn, delta=None, iterations=1, name="rbf_smooth", output=None):
        r"""Gaussian (radial-basis) smoothing of a field over nearby nodes.

        Replaces Quagmire's ``build_rbf_smoother(delta).smooth_fn(fn)``.

        Parameters
        ----------
        delta : float, optional
            Gaussian length scale; default is the mean nearest-node distance.
        iterations : int
            Number of smoothing passes.
        """
        output = self._output_variable(name, output)
        self._write_variable(output, self._rbf_smoother(self._graph_values(fn), iterations, delta))
        return output

    # -------------------------------------------------------------- low points

    def _low_points(self, include_shadows=False, ref_height=0.0):
        nodes = np.arange(self.npoints)
        low = (nodes == self.down_neighbour[1]) & self.bmask & (self._height > ref_height)
        if not include_shadows:
            owned = np.zeros(self.npoints, dtype=bool)
            owned[self._owned] = True
            low &= owned
        return nodes[low]

    def _outflow_points(self):
        nodes = np.arange(self.npoints)
        down = self.down_neighbour[self._downhill_neighbours]
        owned = np.zeros(self.npoints, dtype=bool)
        owned[self._owned] = True
        return nodes[(down == nodes) & ~self.bmask & owned]

    def identify_low_points(self, ref_height=0.0):
        """Interior local minima above ``ref_height``, as local dofs of the P1 variables."""
        return self._var_indices(self._low_points(ref_height=ref_height))

    def identify_global_low_points(self, ref_height=0.0):
        """Number of interior local minima over the whole mesh."""
        count = np.zeros(self.npoints)
        count[self._low_points(ref_height=ref_height)] = 1.0
        self.lvec.setArray(count)
        self.dm.localToGlobal(self.lvec, self.gvec)
        return int(round(self.gvec.sum()))

    def identify_outflow_points(self):
        """Boundary nodes where flow leaves the mesh, as local dofs of the P1 variables."""
        return self._var_indices(self._outflow_points())

    def identify_flat_spots(self, threshold=1.0e-3):
        """Nodes whose smoothed slope is below ``threshold`` times its global maximum."""
        smooth_slope = self._local_area_smoothing(self._graph_values(self.slope), its=1, centre_weight=0.5)
        flat = smooth_slope < threshold * self._global_max(smooth_slope)
        flat[np.setdiff1d(np.arange(self.npoints), self._owned)] = False
        return self._var_indices(np.where(flat)[0])

    def catchments(self, include_low_points=False, name="catchment", output=None):
        """Label every node with the catchment it drains to.

        Each sink (an outflow node, and optionally an interior low point) gets an
        integer label ``0, 1, 2, ...``; the label is carried up the steepest-descent
        tree (``uphill[1]``), so the catchments are unique whatever
        ``downhill_neighbours`` is. Nodes that drain to no labelled sink get ``-1``.

        Returns
        -------
        catchment : MeshVariable
            The label of every node (stored as a float).
        n_catchments : int
            Number of labelled sinks over the whole mesh.
        """
        nodes = np.arange(self.npoints)
        owned = np.zeros(self.npoints, dtype=bool)
        owned[self._owned] = True
        sink = (self.down_neighbour[1] == nodes) & owned
        if not include_low_points:
            sink &= ~self.bmask
        sinks = nodes[sink]

        # Small consecutive labels, numbered in global node order on every rank
        global_ids = self.lgmap_row.apply(sinks.astype(PETSc.IntType))
        all_ids = np.unique(np.concatenate(self.dm.comm.tompi4py().allgather(global_ids)))
        labels = np.searchsorted(all_ids, global_ids).astype(float)

        label = self._uphill_propagation(sinks, labels, its=max(10 * self.npoints, 1000), fill=-1)
        output = self._output_variable(name, output)
        self._write_variable(output, label)
        return output, int(all_ids.size)

    def uphill_propagation(self, points, values, fill=-1.0, its=1000, scale=1.0,
                           name="uphill_propagation", output=None):
        """Carry ``values`` from the nodes ``points`` up the steepest-descent tree.

        Quagmire's ``uphill_propagation``: every node upstream of a source takes
        the largest source value that reaches it, the rest keep ``fill``. With
        the outflow points of the largest catchments as sources and
        ``0, 1, 2, ...`` as values this labels those catchments (see also
        :meth:`catchments`, which labels all of them).

        Parameters
        ----------
        points : array_like of int
            Local dofs of the P1 variables (as returned by
            :meth:`identify_outflow_points` / :meth:`identify_low_points`).
        values : array_like of float
            One value per point.

        Returns
        -------
        MeshVariable
        """
        points = np.asarray(points, dtype=np.int64).ravel()
        values = np.asarray(values, dtype=float).ravel()
        graph_of_var = np.full(self.topography.coords_nd.shape[0], -1, dtype=np.int64)
        graph_of_var[self._var_index] = self._owned
        nodes = graph_of_var[points]
        keep = nodes >= 0
        label = self._uphill_propagation(nodes[keep], values[keep], scale=scale, its=its, fill=fill)
        output = self._output_variable(name, output)
        self._write_variable(output, label)
        return output

    def downstream_slope(self, kind="steepest"):
        r"""Slope along the flow network (graph array): an upwind slope.

        The slope to receiver :math:`r_k` of node :math:`i` is the drop over the
        distance, :math:`s_{ik} = \max(h_i - h_{r_k}, 0) / |\mathbf{x}_i - \mathbf{x}_{r_k}|`;
        0 at sinks.

        kind : {"steepest", "weighted"}
            ``"steepest"`` (default): :math:`S_i = \max_k s_{ik}`, the bed slope
            of steepest descent, whatever ``downhill_neighbours`` is.
            ``"weighted"``: :math:`S_i = \sum_k w_{ik} s_{ik}` with the routing
            weights ``down_weights``; with several receivers this averages in
            gentler directions and is biased low by 20-30 %
            (examples/2_Benchmarks_Analytic/B5).

        Unlike the nodal slope (``slope``, the gradient of the P1 field averaged
        at the node, a centred difference that includes the valley walls), it
        depends only on the node and its receivers. That makes explicit
        stream-power erosion stable (examples/2_Benchmarks_Analytic/B4, B5), and its steady
        state is that of the flow network. It is a directional slope, so it is
        smaller than :math:`|\nabla h|` by the cosine of the angle between the
        receiver edge and the gradient (a few percent with
        ``neighbour_rule="slope"``).
        """
        if kind not in ("steepest", "weighted"):
            raise ValueError(f"kind must be 'steepest' or 'weighted', got {kind!r}")
        nodes = np.arange(self.npoints)
        result = np.zeros(self.npoints)
        for k in range(self._downhill_neighbours):
            down = self.down_neighbour[k + 1]
            distance = self._down_distance(k)
            drop = np.maximum(self._height - self._height[down], 0.0)
            gradient = np.where(down != nodes, drop / np.where(distance > 0.0, distance, 1.0), 0.0)
            if kind == "steepest":
                result = np.maximum(result, gradient)
            else:
                result += self.down_weights[k] * gradient
        return self._sync(result)

    def _set_height(self, height):
        """Write graph-local heights into ``topography`` and rebuild the flow network."""
        height = self._sync(height)
        self._write_variable(self.topography, height)
        self._rebuild_flow_routing(height=height)

    def _neighbour_height_extremes(self, nodes):
        """Lowest and highest edge-neighbour height of each of ``nodes``."""
        neighbours = self.natural_neighbours[nodes, 1:]
        valid = neighbours >= 0
        heights = self._height[np.where(valid, neighbours, 0)]
        lowest = np.where(valid, heights, np.inf).min(axis=1)
        highest = np.where(valid, heights, -np.inf).max(axis=1)
        return lowest, highest

    def _uphill_propagation(self, points, values, scale=1.0, its=1000, fill=-1):
        """Spread ``values`` from ``points`` up the steepest-descent tree.

        Every node takes the largest value carried up to it; nodes that no
        source drains reach keep ``fill``.
        """
        local_id = self.lvec.copy()
        global_id = self.gvec.copy()

        identifier = np.full(self.npoints, fill + 1.0)
        if len(points):
            identifier[points] = values + 1
        local_id.setArray(identifier)
        self.dm.localToGlobal(local_id, global_id)

        delta = global_id.copy()
        delta.abs()
        rtolerance = delta.max()[1] * 1.0e-10

        for _ in range(its):
            self._uphill_matrix().mult(global_id, self.gvec)
            delta.setArray(self.gvec)
            delta.axpy(-1.0, global_id)
            delta.abs()
            if delta.max()[1] < rtolerance:
                break
            if scale != 1.0:
                self.gvec.scale(scale)
            self.dm.globalToLocal(self.gvec, local_id)
            global_id.setArray(self.gvec)
            identifier = self._sync(np.maximum(identifier, local_id.array))

        local_id.destroy()
        global_id.destroy()
        delta.destroy()
        return identifier - 1

    def low_points_local_patch_fill(self, its=2, smoothing_steps=1, ref_height=0.0, fraction=0.25):
        """Raise each pit a ``fraction`` of the way from its lowest to its highest neighbour.

        With ``smoothing_steps > 0`` the correction is spread over the
        surrounding nodes by RBF smoothing; ``fraction`` near 1 then works well,
        otherwise about 0.25 is better. Repeated ``its`` times.
        """
        t = perf_counter()
        for _ in range(its):
            if self.identify_global_low_points(ref_height) == 0:
                break
            low = self._low_points(ref_height=ref_height)
            h = self._height
            new_height = h.copy()
            weight = np.zeros(self.npoints)
            if low.size:
                lowest, highest = self._neighbour_height_extremes(low)
                new_height[low] = (1.0 - fraction) * lowest + fraction * highest
                rows = self.natural_neighbours[low]
                weight[rows[rows >= 0]] = 1.0

            smooth_weight = self._rbf_smoother(weight, iterations=smoothing_steps)
            smooth_weight /= self._global_max(smooth_weight)
            smooth_height = self._rbf_smoother(new_height, iterations=smoothing_steps)
            self._set_height(np.maximum(smooth_weight * smooth_height + (1.0 - smooth_weight) * h, h))
        self._report("low point patch fill", t)

    def low_points_local_flood_fill(self, its=99999, scale=1.0, smoothing_steps=2, ref_height=0.0):
        """Flood each pit up to its lowest neighbour and spread the fill uphill."""
        t = perf_counter()
        low = self._low_points(ref_height=ref_height)
        h = self._height
        fill_height = np.zeros(0)
        if low.size:
            fill_height = self._neighbour_height_extremes(low)[0] - h[low]

        new_h = self._sync(self._uphill_propagation(low, fill_height, scale=scale, its=its, fill=0.0))
        smoothed = self._rbf_smoother(new_h, iterations=smoothing_steps)
        self._set_height(np.maximum(0.0, smoothed) + h)
        self._report("low point flood fill", t)

    def _partition_free_ids(self, nodes):
        """Ids 0..n-1 for owned graph ``nodes`` (all ranks), ordered by their coordinates."""
        coords = np.round(self.coords[nodes], 12)
        if self.dm.comm.size > 1:
            comm = self.dm.comm.tompi4py()
            gathered = comm.allgather(coords)
            counts = [g.shape[0] for g in gathered]
            all_coords = np.vstack([g.reshape(-1, self.coords.shape[1]) for g in gathered])
            offset = int(np.sum(counts[:comm.rank]))
        else:
            all_coords, offset = coords.reshape(-1, self.coords.shape[1]), 0
        if all_coords.shape[0] == 0:
            return np.zeros(0, dtype=PETSc.IntType)
        order = np.lexsort(all_coords.T[::-1])
        rank_of = np.empty_like(order)
        rank_of[order] = np.arange(order.size)
        return rank_of[offset:offset + len(nodes)].astype(PETSc.IntType)

    def low_points_swamp_fill(self, its=1000, ref_height=0.0, ref_gradient=1.0e-7,
                              fluctuation_strength=0.0):
        """Fill every closed catchment up to its spill point, with a small slope towards it.

        Each low point's catchment is found by propagating its id uphill. The
        lowest catchment-edge node (the spill point) sets the fill level, and
        the catchment is raised to ``h_spill + gradient * distance`` so that it
        drains towards the spill point.
        """
        comm = self.dm.comm.tompi4py()
        t0 = perf_counter()

        low = self._low_points(ref_height=ref_height)
        # Catchment ids must not depend on the partition: where two catchments
        # meet, the larger id wins (uphill propagation takes the maximum), and
        # spill points of equal height are ordered by id. Number the pits by
        # their coordinates instead of by their global dof index.
        low_global = self._partition_free_ids(low)
        catchment = self._uphill_propagation(low, low_global, its=its, fill=-999999).astype(PETSc.IntType)
        height = self._height.copy()

        # Catchment-edge nodes: a lower neighbour belongs to another catchment
        nn = self.natural_neighbours
        other = (catchment[nn] - catchment.reshape(-1, 1)) * self.natural_neighbours_mask
        lower = (height[nn] - height.reshape(-1, 1)) * self.natural_neighbours_mask < 0.0
        edges = np.unique(np.hstack((np.where((other * lower).any(axis=1))[0], np.where(~self.bmask)[0])))

        cdim = self.coords.shape[1]
        spills = np.empty(edges.shape[0], dtype=[("c", int), ("h", float), ("x", float, (cdim,))])
        spills["c"] = catchment[edges]
        spills["h"] = height[edges]
        spills["x"] = self.coords[edges]
        spills = spills[np.lexsort((spills["h"], spills["c"]))]   # by catchment, then height
        _, first = np.unique(spills["c"], return_index=True)
        spill_points = spills[first]

        gathered = comm.gather(spill_points, root=0)
        if comm.rank == 0:
            all_spills = np.hstack(gathered)
            all_spills = all_spills[np.lexsort((all_spills["h"], all_spills["c"]))]
            _, first = np.unique(all_spills["c"], return_index=True)
            all_spills = all_spills[first]
        else:
            all_spills = None
        all_spills = comm.bcast(all_spills, root=0)

        gradient = ref_gradient / self.delta
        # -inf, not 0 (as in Quagmire): nodes outside every filled catchment keep
        # their height; a zero start lifted all negative heights (the sea) to 0.
        raised = np.full_like(height, -np.inf)
        for spill in all_spills:
            this_catchment = int(spill["c"])
            # negative ids drain to the mesh boundary and need no fill
            if this_catchment < 0:
                continue
            nodes = np.where(catchment == this_catchment)[0]
            if nodes.size == 0:
                continue
            distance = np.linalg.norm(self.coords[nodes] - spill["x"], axis=1)
            fluctuation = fluctuation_strength * gradient * distance.mean() * np.random.random(distance.shape)
            raised[nodes] = spill["h"] + gradient * distance + fluctuation

        self._set_height(np.maximum(height, self._sync(raised)))
        self._report("low point swamp fill", t0)


# ---------------------------------------------------------------- depressions, flats and breaching
# Serial algorithms on the whole node graph (global ids; ``neighbours`` padded with -1), run on
# rank 0 by :meth:`Quagmire._least_cost_routing` and :meth:`Quagmire.breach_depressions`.

def _edge_list(neighbours, coords):
    """Every directed edge ``(i, j)`` of the graph and its length."""
    n, width = neighbours.shape
    i = np.repeat(np.arange(n), width)
    j = neighbours.ravel()
    keep = j >= 0
    i, j = i[keep], j[keep]
    return i, j, np.linalg.norm(coords[i] - coords[j], axis=1)


def _position_key(coords):
    """A key that orders nodes by position (the same on any partition), for ties."""
    weights = np.array([0.7548776662466927, 0.5698402909980532, 0.4301597090019468])
    return coords @ weights[: coords.shape[1]]


def _priority_flood(h, seed, neighbours, key):
    """Water level and parent of every node: a priority flood from the ``seed`` nodes.

    Keyed by (level, height): the filled level of priority-flood, and at equal level the
    original height, so inside a depression the search goes down its lowest cells first.
    Exact ties are taken in the order of ``key`` (position), so the result does not depend
    on the partition.
    """
    import heapq

    n = h.size
    level = h.tolist()
    parent = list(range(n))
    visited = seed.tolist()
    tie = key.tolist()
    heap = [(level[i], level[i], tie[i], i) for i in np.flatnonzero(seed)]
    heapq.heapify(heap)
    table = neighbours.tolist()
    height = h.tolist()
    while heap:
        lev, _, _, c = heapq.heappop(heap)
        for m in table[c]:
            if m < 0 or visited[m]:
                continue
            visited[m] = True
            parent[m] = c
            lm = height[m] if height[m] > lev else lev
            level[m] = lm
            heapq.heappush(heap, (lm, height[m], tie[m], m))
    return np.asarray(level), np.asarray(parent, dtype=np.int64)


def _ponded_routes(h, level, parent, seed, neighbours, coords, flat_gradients, tolerance):
    """Where each node in a depression or on a flat drains to (-1 for the other nodes).

    Nodes under water (level above the height) and nodes with no lower neighbour drain to
    their parent. With ``flat_gradients``, nodes of an exactly flat patch of those (equal
    heights within ``tolerance``, two nodes or more) drain instead down the patch's own
    gradient, ``2 * towards + away`` (Barnes, Lehman & Mulla 2014): ``towards`` is the
    distance to the patch's outlets (its nodes whose parent is outside the patch), and
    ``away`` the distance from the higher ground around it, subtracted from its largest
    value. Every node of a patch then has a neighbour with a lower value on its shortest
    path to an outlet, so the flow leaves the patch, gathered along its middle.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra

    n = h.size
    nodes = np.arange(n)
    valid = neighbours >= 0
    safe = np.where(valid, neighbours, 0)
    lower = (np.where(valid, level[safe], np.inf) < level[:, None]).any(axis=1)
    ponded = ~seed & ((level > h) | ~lower) & (parent != nodes)
    route = np.where(ponded, parent, -1)
    if not (flat_gradients and ponded.any()):
        return route

    i, j, length = _edge_list(neighbours, coords)
    flat_edge = ponded[i] & ponded[j] & (np.abs(h[i] - h[j]) <= tolerance)
    fi, fj, fl = i[flat_edge], j[flat_edge], np.maximum(length[flat_edge], 1.0e-300)
    if fi.size == 0:
        return route
    graph = csr_matrix((fl, (fi, fj)), shape=(n, n))
    _, label = connected_components(graph, directed=False)
    size = np.bincount(label)
    flat = ponded & (size[label] >= 2)
    if not flat.any():
        return route

    outlet = flat & ~(flat[parent] & (label[parent] == label))
    higher = np.zeros(n, dtype=bool)
    up = valid & (np.where(valid, h[safe], -np.inf) > h[:, None] + tolerance)
    higher[flat] = up[flat].any(axis=1)

    towards = dijkstra(graph, directed=False, indices=np.flatnonzero(outlet), min_only=True)
    away = np.zeros(n)
    if higher.any():
        from_high = dijkstra(graph, directed=False, indices=np.flatnonzero(higher), min_only=True)
        finite = np.isfinite(from_high) & flat
        largest = np.zeros(label.max() + 1)
        np.maximum.at(largest, label[finite], from_high[finite])
        away = np.where(finite, largest[label] - from_high, 0.0)
    value = 2.0 * towards + away

    # each non-outlet node of a flat drains to its neighbour in the flat down the steepest
    # fall of the value; outlets keep their parent
    inside = flat_edge.copy()
    inside[flat_edge] = flat[fi] & (label[fi] == label[fj]) & ~outlet[fi] & np.isfinite(value[fi])
    ci, cj = i[inside], j[inside]
    fall = (value[cj] - value[ci]) / np.maximum(length[inside], 1.0e-300)
    order = np.lexsort((fall, ci))
    first = order[np.unique(ci[order], return_index=True)[1]]
    downhill = fall[first] < 0.0
    route[ci[first][downhill]] = cj[first][downhill]

    # a route through a patch and back into it could close a loop: send any node that
    # leads into a loop back to its parent (the parents alone have no loop)
    for _ in range(8):
        looped = _nodes_into_loops(route, ponded)
        if not looped.any():
            break
        route[looped] = parent[looped]
    return route


def _nodes_into_loops(route, ponded):
    """Nodes whose route, followed through ponded nodes, never ends (pointer doubling)."""
    n = route.size
    nodes = np.arange(n)
    step = np.where(ponded & (route >= 0), route, nodes)
    step = np.where(ponded[step], step, nodes)          # leaving the ponded nodes ends the walk
    jump = step.copy()
    for _ in range(int(np.ceil(np.log2(max(n, 2)))) + 1):
        jump = jump[jump]
    return step[jump] != jump


def _breach(h, seed, neighbours, coords, max_depth, max_length):
    """Least-cost breaching of every pit (Lindsay 2016); returns new heights and a report."""
    import heapq

    h = h.astype(float).copy()
    n = h.size
    table = neighbours.tolist()
    xyz = coords
    valid = neighbours >= 0
    safe = np.where(valid, neighbours, 0)

    def is_pit(i):
        nb = neighbours[i][neighbours[i] >= 0]
        return not seed[i] and nb.size > 0 and not (h[nb] < h[i]).any()

    key = _position_key(coords)
    lowest_neighbour = np.where(valid, h[safe], np.inf).min(axis=1)
    candidates = np.flatnonzero(~seed & (lowest_neighbour >= h))
    candidates = candidates[np.lexsort((_position_key(coords)[candidates], h[candidates]))]
    breached, left, lowered, largest = 0, 0, 0, 0.0
    for p in candidates:
        if not is_pit(p):
            continue
        hp = h[p]
        cost = {p: 0.0}
        cut_length = {p: 0.0}
        came = {p: -1}
        heap = [(0.0, key[p], p)]
        target = -1
        while heap:
            c_cost, _, c = heapq.heappop(heap)
            if c_cost > cost.get(c, np.inf):
                continue
            if c != p and (h[c] < hp or seed[c]):
                target = c
                break
            for m in table[c]:
                if m < 0:
                    continue
                rise = h[m] - hp
                if rise > max_depth:
                    continue
                edge = float(np.linalg.norm(xyz[m] - xyz[c]))
                above = rise > 0.0 and not (h[m] < hp or seed[m])
                length_m = cut_length[c] + (edge if above else 0.0)
                if length_m > max_length:
                    continue
                new = c_cost + max(rise, 0.0) * edge
                if new < cost.get(m, np.inf):
                    cost[m], cut_length[m], came[m] = new, length_m, c
                    heapq.heappush(heap, (new, key[m], m))
        if target < 0:
            left += 1
            continue
        path = [target]
        while path[-1] != p:
            path.append(came[path[-1]])
        path = path[::-1]                                # pit ... target
        steps = len(path) - 1
        drop = (hp - h[target]) if h[target] < hp else 1.0e-9 * max(1.0, abs(hp))
        inner = np.asarray(path[1:-1], dtype=np.int64)
        profile = hp - drop * np.arange(1, steps) / steps            # a steady fall to the target
        cut = np.maximum(h[inner] - profile, 0.0)
        if cut.size and cut.max() > max_depth:                    # the fall itself made it too deep
            left += 1
            continue
        h[inner] = np.minimum(h[inner], profile)
        largest = max(largest, float(cut.max()) if cut.size else 0.0)
        lowered += int(np.count_nonzero(cut))
        breached += 1
    return h, {"breached": breached, "left": left, "largest_cut": largest, "lowered": lowered}

