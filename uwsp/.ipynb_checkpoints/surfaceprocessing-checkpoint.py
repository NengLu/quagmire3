r"""Surface processes on an underworld3 mesh: Quagmire flow routing rebuilt for UW3.

Quagmire (Moresi, Mather, Beucher; https://github.com/underworldcode/quagmire)
routes water and sediment down a topographic surface :math:`h(x, y)` using a
sparse *downhill matrix* :math:`\mathbf{D}` built on the node graph of a mesh.
This module rebuilds that machinery on top of an underworld3 mesh:

* the mesh comes from :mod:`underworld3.meshing` (gmsh), not from stripy;
* the node graph, cell table, nodal areas and boundary nodes are read from the
  mesh's DMPlex (see :mod:`uwsp._topology`);
* fields are :class:`underworld3.discretisation.MeshVariable` objects, so every
  result can be used directly in sympy expressions (``var.sym``), in
  :func:`underworld3.function.evaluate`, and in underworld3 solvers;
* the slope :math:`|\nabla h|` is an L2 projection
  (:class:`underworld3.systems.Projection`), and hillslope diffusion is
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

Reference: Quagmire, Copyright 2016-2020 Louis Moresi, Ben Mather, Romain
Beucher (LGPL-3.0). UW3 version: Neng Lu, ANU.
"""

import abc
from contextlib import contextmanager
from time import perf_counter

import numpy as np
import sympy
from petsc4py import PETSc

import underworld3 as uw
from underworld3.utilities._plex_topology import fill_section

from . import _topology


class SurfaceProcesses(abc.ABC):
    """Base class for a surface-process model attached to an underworld3 mesh."""

    def __init__(self, mesh):
        self._mesh = mesh

    @property
    def mesh(self):
        """The underworld3 mesh that carries the surface."""
        return self._mesh

    @abc.abstractmethod
    def _init_model(self):
        """Create the model's variables and data structures."""


class Quagmire(SurfaceProcesses):
    r"""Flow routing, upstream integrals and pit handling on a 2D underworld3 mesh.

    Parameters
    ----------
    mesh : underworld3.discretisation.Mesh
        A 2D mesh (triangles or quadrilaterals), for example from
        :func:`underworld3.meshing.UnstructuredSimplexBox` or
        :func:`underworld3.meshing.Annulus`.
    downhill_neighbours : int, default=2
        Number :math:`N` of lowest neighbours that share each node's flux.
        ``1`` is classic steepest-descent (D8-like) routing.
    outflow_boundaries : sequence of str, optional
        Names of the mesh boundaries (``mesh.boundaries``) through which water
        and sediment may leave. Default: every external boundary. Nodes on the
        remaining boundaries are treated as interior, so a pit there is a low
        point rather than an outflow.
    verbose : bool, default=False
        Report timings of each rebuild.

    Attributes
    ----------
    topography : MeshVariable
        Height :math:`h` (P1). Change it inside :meth:`deform_topography` (or with
        :meth:`set_topography`) so that the flow network is rebuilt.
    slope : MeshVariable
        :math:`|\nabla h|`, L2-projected after each topography change.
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

    def __init__(self, mesh, downhill_neighbours=2, outflow_boundaries=None, verbose=False):
        super().__init__(mesh)
        if mesh.dim != 2:
            raise ValueError(f"Quagmire flow routing needs a 2D mesh, got dim={mesh.dim}")

        self._downhill_neighbours = int(downhill_neighbours)
        self._outflow_boundaries = outflow_boundaries
        self.verbose = verbose
        self.timings = {}
        self.downhillMat = None

        self._init_model()

    # ------------------------------------------------------------------ setup

    def _init_model(self):
        mesh = self._mesh

        self.topography = uw.discretisation.MeshVariable("h", mesh, 1, degree=1, varsymbol=r"h")
        self.slope = uw.discretisation.MeshVariable(
            "slope", mesh, 1, degree=1, varsymbol=r"\left| \nabla h \right|"
        )
        self.upstream_area = uw.discretisation.MeshVariable("A_up", mesh, 1, degree=1, varsymbol=r"A")
        self.nodal_area = uw.discretisation.MeshVariable("A_node", mesh, 1, degree=1, varsymbol=r"A_i")
        self.mask = uw.discretisation.MeshVariable("mask", mesh, 1, degree=1, varsymbol=r"\mathcal{M}")

        grad_h = self.topography.gradient()
        self._slope_solver = uw.systems.Projection(mesh, self.slope)
        self._slope_solver.uw_function = sympy.sqrt(grad_h[0] ** 2 + grad_h[1] ** 2)
        self._slope_solver.smoothing = 1.0e-6

        t = perf_counter()
        self._build_node_graph()
        self._build_rbf_weights()
        self._report("node graph", t)

    def _build_node_graph(self):
        """Read the node graph from the plex onto a 1-cell-overlap clone of the mesh DM.

        Flow routing needs the *complete* neighbourhood of every owned node.
        The solver DM is not overlapped, so a node on a partition seam does not
        see the cells beyond it. The graph therefore lives on a clone with one
        layer of overlap and its own P1 section, exactly as Quagmire used an
        overlapped DM. In serial the clone is the mesh DM itself.
        """
        mesh = self._mesh

        dm = mesh.dm.clone()
        if uw.mpi.size > 1:
            dm.distributeOverlap(1)
        v_start, v_end = dm.getDepthStratum(0)
        section = PETSc.Section().create(comm=dm.comm)
        fill_section(section, dm, np.arange(v_start, v_end), 1)
        dm.setLocalSection(section)

        self.dm = dm
        self.gvec = dm.createGlobalVector()
        self.lvec = dm.createLocalVector()
        self._DX0 = self.gvec.duplicate()
        self._DX1 = self.gvec.duplicate()
        self._dDX = self.gvec.duplicate()
        self.npoints = self.lvec.getSize()

        # Ghost nodes are the vertices that are leaves of the point SF. Their
        # matrix rows belong to another rank, so the row map sends them to -1
        # (dropped by MatSetValuesLocal); columns keep the true global index.
        _, dof = _topology.vertex_offsets(dm, section)
        ghost = np.zeros(self.npoints, dtype=bool)
        if dm.comm.size > 1:
            _, leaves, remote = dm.getPointSF().getGraph()
            if leaves is None:
                leaves = np.arange(len(remote))
            leaves = np.asarray(leaves)
            ghost_vertices = leaves[(leaves >= v_start) & (leaves < v_end)]
            ghost[dof[ghost_vertices - v_start]] = True
        self._owned = np.where(~ghost)[0]

        self.lgmap_col = dm.getLGMap()
        row = self.lgmap_col.indices.copy()
        row[ghost] = -1
        self.lgmap_row = PETSc.LGMap().create(row, comm=dm.comm)
        self.sizes = (self.gvec.getSizes(), self.gvec.getSizes())

        # Node coordinates in graph order
        cdim = dm.getCoordinateDim()
        coord_offsets = _topology.vertex_offsets(dm, dm.getCoordinateSection())[1]
        flat = dm.getCoordinatesLocal().array
        self.coords = np.empty((self.npoints, cdim))
        self.coords[dof] = flat[coord_offsets[:, None] + np.arange(cdim)]

        # Graph tables
        self._cells = _topology.cell_vertex_table(dm, section)
        edges = _topology.edge_table(dm, section)
        self.natural_neighbours, self.natural_neighbours_count = _topology.natural_neighbour_table(
            edges, self.npoints
        )
        self.natural_neighbours_mask = self.natural_neighbours != -1

        area = _topology.nodal_area(dm, self._cells, self.npoints)
        self.area = self._sync(area)

        if self._outflow_boundaries is None:
            label_values = [("All_Boundaries", 1001)]
        else:
            label_values = [
                (name, mesh.boundaries[name].value) for name in self._outflow_boundaries
            ]
        self.bmask = np.ones(self.npoints, dtype=bool)
        self.bmask[_topology.boundary_vertices(dm, section, label_values)] = False

        # Map between graph nodes this rank owns and the local dofs of the P1
        # mesh variables (same points, possibly in a different order).
        tree = uw.kdtree.KDTree(np.ascontiguousarray(self.topography.coords_nd))
        distance, var_index = tree.query(self.coords[self._owned], k=1, sqr_dists=False)
        if distance.size and distance.max() > 1.0e-10 * max(1.0, np.abs(self.coords).max()):
            raise RuntimeError("Node graph and mesh-variable dofs do not coincide")
        self._var_index = np.asarray(var_index, dtype=np.int64)

        self._write_variable(self.nodal_area, self.area)
        self._write_variable(self.mask, self.bmask.astype(float))

    # -------------------------------------------------------------- transfers

    def _sync(self, vector):
        """Fill the ghost entries of a graph-local array from their owners."""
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
        nvar = self.topography.coords_nd.shape[0]
        if isinstance(fn, uw.discretisation.MeshVariable) and fn.mesh is self._mesh \
                and fn.degree == 1 and fn.num_components == 1:
            values = np.asarray(fn.array[:, 0, 0])
        elif isinstance(fn, np.ndarray):
            values = fn.reshape(-1)
        elif np.isscalar(fn):
            values = np.full(nvar, float(fn))
        else:
            if isinstance(fn, uw.discretisation.MeshVariable):
                fn = fn.sym[0]
            values = uw.function.evaluate(fn, self.topography.coords_nd)
            values = np.asarray(values).reshape(nvar, -1)[:, 0]
        if values.shape[0] != nvar:
            raise ValueError(f"Expected {nvar} nodal values, got {values.shape[0]}")

        graph = np.zeros(self.npoints)
        graph[self._owned] = values[self._var_index]
        return self._sync(graph)

    def _write_variable(self, variable, graph_values):
        """Copy a graph-local array into a P1 scalar MeshVariable."""
        values = np.array(variable.array[:, 0, 0])
        values[self._var_index] = graph_values[self._owned]
        variable.array[:, 0, 0] = values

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
        index_set, subdm = self._mesh.dm.createSubDM(self.topography.field_id)
        cells = _topology.cell_vertex_table(self._mesh.dm, subdm.getLocalSection())
        index_set.destroy()
        subdm.destroy()
        return cells

    def node_neighbours(self, node):
        """Edge neighbours of a node, both as local dofs of the P1 mesh variables."""
        lookup = np.full(self.topography.coords_nd.shape[0], -1, dtype=np.int64)
        lookup[self._var_index] = self._owned
        graph_node = lookup[node]
        if graph_node < 0:
            raise ValueError(f"Node {node} is not owned by this rank")
        count = self.natural_neighbours_count[graph_node]
        return self._var_indices(self.natural_neighbours[graph_node, 1:count])

    def _rebuild_flow_routing(self):
        t = perf_counter()
        self._height = self._graph_values(self.topography)
        self._build_downhill_matrix()
        self._report("downhill matrices", t)

        t = perf_counter()
        self._write_variable(self.upstream_area, self.cumulative_flow(self.area))
        self.low_points = self._low_points()
        self.outflow_points = self._outflow_points()
        self._report("upstream area", t)

        t = perf_counter()
        self._slope_solver.solve()
        # The L2 projection of |grad h| can undershoot below zero near kinks.
        self.slope.array[:, 0, 0] = np.maximum(np.asarray(self.slope.array[:, 0, 0]), 0.0)
        self._report("slope", t)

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
        """The 1st..N-th lowest neighbour of each node (the node itself if it is lower)."""
        nodes = np.arange(self.npoints)
        nheight = self._height[self.natural_neighbours]
        nheight[~self.natural_neighbours_mask] = np.finfo(nheight.dtype).max
        order = np.argsort(nheight, axis=1)

        # Rank of the node itself among its neighbours: if it is lower than the
        # n-th neighbour, it has fewer than n downhill directions and the extra
        # weight goes back to the steepest one.
        self_rank = np.where(order == 0)[1]

        index1 = self.natural_neighbours[nodes, order[:, 0]]
        self.down_neighbour = {1: index1.astype(PETSc.IntType)}
        for n in range(2, self._downhill_neighbours + 1):
            index_n = self.natural_neighbours[nodes, order[:, n - 1]]
            failed = self_rank < n
            index_n[failed] = index1[failed]
            self.down_neighbour[n] = index_n.astype(PETSc.IntType)

    def _build_adjacency_matrices(self):
        self._build_down_neighbour_arrays()

        self.adjacency = {}
        self.uphill = {}
        indptr = np.arange(0, self.npoints + 1, dtype=PETSc.IntType)
        nodes = indptr[:-1]
        data = np.ones(self.npoints)

        for n in range(1, self._downhill_neighbours + 1):
            data[self.down_neighbour[n] == nodes] = 0.0
            matrix = self._adjacency_matrix_template()
            matrix.assemblyBegin()
            matrix.setValuesLocalCSR(indptr, self.down_neighbour[n], data)
            matrix.assemblyEnd()
            self.uphill[n] = matrix.copy()
            self.adjacency[n] = matrix.transpose()

    def _build_downhill_matrix(self):
        self._build_adjacency_matrices()

        weights = np.empty((self._downhill_neighbours, self.npoints))
        for k in range(self._downhill_neighbours):
            down = self.down_neighbour[k + 1]
            slope = np.abs(self._height - self._height[down] + 1.0e-10) / (
                1.0e-10 + np.linalg.norm(self.coords - self.coords[down], axis=1)
            )
            weights[k] = np.sqrt(slope)
        weights /= weights.sum(axis=0)

        w = self.gvec.duplicate()
        if self.downhillMat is not None:
            self.downhillMat.destroy()
        self.downhillMat = None
        for k in range(self._downhill_neighbours):
            self.lvec.setArray(weights[k])
            self.dm.localToGlobal(self.lvec, w)
            matrix = self.adjacency[k + 1].copy()
            matrix.diagonalScale(R=w)
            if self.downhillMat is None:
                self.downhillMat = matrix
            else:
                self.downhillMat += matrix
                matrix.destroy()
        w.destroy()

    # ------------------------------------------------------ upstream integrals

    def cumulative_flow(self, vector, uphill=False, maximum_its=None, verbose=False):
        r"""Cascade a graph-local array downhill: :math:`\sum_{n \ge 0} \mathbf{D}^n \mathbf{v}`.

        This is the low-level Quagmire operator on graph-local arrays. Most models
        use :meth:`upstream_integral`, which takes fields and returns a MeshVariable.
        """
        niter, flow = self._cumulative_flow_verbose(vector, uphill=uphill,
                                                     maximum_its=maximum_its, verbose=verbose)
        return flow

    def _cumulative_flow_verbose(self, vector, uphill=False, maximum_its=None, verbose=False):
        if self.downhillMat is None:
            raise RuntimeError("Set the topography (set_topography / deform_topography) first")
        maximum_its = maximum_its or np.iinfo(np.int64).max

        matrix = self.downhillMat.copy().transpose() if uphill else self.downhillMat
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

        if uphill:
            matrix.destroy()
        self.dm.globalToLocal(DX0, self.lvec)
        return niter, self.lvec.array.copy()

    def upstream_integral(self, fn, name="upstream_integral", output=None):
        r"""Upstream integral :math:`\int_{\mathrm{up}} f\, dA` of a field.

        Parameters
        ----------
        fn : sympy expression, MeshVariable, number or nodal array
            The integrand :math:`f`, for example rainfall.
        name : str
            Name of the MeshVariable created for the result.
        output : MeshVariable, optional
            P1 scalar variable to write the result into instead.

        Returns
        -------
        MeshVariable
            The integral at every node; use ``.sym[0]`` in expressions.
        """
        output = self._output_variable(name, output)
        values = self.cumulative_flow(self._graph_values(fn) * self.area)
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

    def _set_height(self, height):
        """Write graph-local heights into ``topography`` and rebuild the flow network."""
        with self.deform_topography():
            self._write_variable(self.topography, self._sync(height))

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
            self.uphill[1].mult(global_id, self.gvec)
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
        low_global = self.lgmap_row.apply(low.astype(PETSc.IntType))
        catchment = self._uphill_propagation(low, low_global, its=its, fill=-999999).astype(PETSc.IntType)
        height = self._height.copy()

        # Catchment-edge nodes: a lower neighbour belongs to another catchment
        nn = self.natural_neighbours
        other = (catchment[nn] - catchment.reshape(-1, 1)) * self.natural_neighbours_mask
        lower = (height[nn] - height.reshape(-1, 1)) * self.natural_neighbours_mask < 0.0
        edges = np.unique(np.hstack((np.where((other * lower).any(axis=1))[0], np.where(~self.bmask)[0])))

        spills = np.empty(edges.shape[0], dtype=[("c", int), ("h", float), ("x", float), ("y", float)])
        spills["c"] = catchment[edges]
        spills["h"] = height[edges]
        spills["x"] = self.coords[edges, 0]
        spills["y"] = self.coords[edges, 1]
        spills.sort(axis=0)
        _, first = np.unique(spills["c"], return_index=True)
        spill_points = spills[first]

        gathered = comm.gather(spill_points, root=0)
        if comm.rank == 0:
            all_spills = np.hstack(gathered)
            all_spills.sort(axis=0)
            _, first = np.unique(all_spills["c"], return_index=True)
            all_spills = all_spills[first]
        else:
            all_spills = None
        all_spills = comm.bcast(all_spills, root=0)

        gradient = ref_gradient / self.delta
        raised = np.zeros_like(height)
        for spill in all_spills:
            this_catchment = int(spill["c"])
            # negative ids drain to the mesh boundary and need no fill
            if this_catchment < 0:
                continue
            nodes = np.where(catchment == this_catchment)[0]
            if nodes.size == 0:
                continue
            distance = np.linalg.norm(self.coords[nodes] - np.array([spill["x"], spill["y"]]), axis=1)
            fluctuation = fluctuation_strength * gradient * distance.mean() * np.random.random(distance.shape)
            raised[nodes] = spill["h"] + gradient * distance + fluctuation

        self._set_height(np.maximum(height, self._sync(raised)))
        self._report("low point swamp fill", t0)
