r"""River networks on a quagmire3 surface: flow distance, :math:`\chi`, :math:`k_{sn}`, channels.

The network is the steepest-descent tree of :class:`quagmire3.Quagmire`: every node
drains to its first receiver ``sp.down_neighbour[1]`` (whatever
``downhill_neighbours`` is), as in TopoToolbox, landspy and UWG_QiXiang. The
drainage area is Quagmire's upstream area :math:`A` (``sp.upstream_area``),
and channels are the nodes with :math:`A \ge A_{\mathrm{c}}`.

Definitions (Perron & Royden 2013; Wobus et al. 2006)
-----------------------------------------------------

Flow distance to the outlet, and the integral quantity :math:`\chi`,

.. math::

    L(x) = \int_{x_b}^{x} dx', \qquad
    \chi(x) = \int_{x_b}^{x} \left(\frac{A_0}{A(x')}\right)^{\theta_{\mathrm{ref}}} dx',

integrated up the tree from the outlet :math:`x_b`. On the graph each node adds
the term of its own edge to its receiver :math:`r(i)`,

.. math::

    \chi_i = \chi_{r(i)} + d_{i,r(i)} \left(\frac{A_0}{A_i}\right)^{\theta_{\mathrm{ref}}}, \qquad \chi_{\mathrm{outlet}} = 0 .

With the stream power law at steady state, :math:`S = k_s A^{-\theta}`, the
elevation is linear in :math:`\chi` when :math:`\theta_{\mathrm{ref}} = \theta`:
:math:`z = z_b + k_{sn} A_0^{-\theta} \chi`. Two normalised steepness indices are given:

* ``ksn_local`` :math:`= S\, A^{\theta_{\mathrm{ref}}}`, a sympy expression of
  the channel slope ``S`` (:meth:`quagmire3.Quagmire.downstream_slope`) and
  :math:`A`, evaluated node by node (the slope–area form);
* ``ksn`` :math:`= A_0^{\theta_{\mathrm{ref}}}\, dz/d\chi`, the least-squares
  slope of :math:`z` against :math:`\chi` over a window of ``2 npoints + 1``
  channel nodes along the main stem (landspy's ``calculateGradients``).

Both equal :math:`k_s` of a steady-state landscape.

The sums up the tree are done by pointer jumping (:func:`tree_integral`): each
pass doubles the length of the path that every node has summed, so a
network whose longest path is :math:`L` hops takes :math:`\log_2 L` vectorised
passes. In parallel the tree is gathered on every rank (one value per mesh
node); the fields are written back to MeshVariables on each rank's own nodes.
"""

import numpy as np
import sympy
import underworld3 as uw

from .._view import Viewable, form, record, term

__all__ = ["RiverNetwork", "Channel", "tree_integral", "tree_root"]


# ---------------------------------------------------------------- tree sums

def tree_root(receiver, max_passes=64):
    """The sink (outlet or pit) each node of a receiver tree drains to.

    ``receiver[i] == i`` marks a sink. Nodes caught in a receiver cycle (a
    flat) are returned with root ``-1``.
    """
    receiver = np.asarray(receiver)
    root = receiver.copy()
    for _ in range(max_passes):
        nxt = root[root]
        if np.array_equal(nxt, root):
            break
        root = nxt
    # in a loop of receivers pointer jumping stops on (or cycles through) a node that is not a sink
    root[receiver[root] != root] = -1
    return root


def tree_integral(receiver, increment, max_passes=64):
    r"""Sum ``increment`` from every node down the receiver tree to its sink.

    Solves :math:`x_i = c_i + x_{r(i)}` with :math:`x = c` at sinks
    (:math:`r(i) = i`), i.e. the uphill integral :math:`(\mathbf I - \mathbf U)^{-1}\mathbf c`
    of the tree, by pointer jumping: :math:`\lceil\log_2 L\rceil` passes for a
    longest path of :math:`L` edges.
    """
    receiver = np.asarray(receiver)
    nodes = np.arange(receiver.size)
    pointer = np.where(receiver == nodes, -1, receiver)
    total = np.array(increment, dtype=float, copy=True)
    for _ in range(max_passes):
        active = pointer >= 0
        if not active.any():
            return total
        target = pointer[active]
        new_total = total.copy()
        new_total[active] = total[active] + total[target]
        new_pointer = pointer.copy()
        new_pointer[active] = pointer[target]
        total, pointer = new_total, new_pointer
    raise RuntimeError("tree_integral: the receivers contain a cycle")


def _window_gradient(x, y, windows, valid):
    """Least-squares slope dy/dx and R^2 of each row of ``windows`` (masked by ``valid``)."""
    w = valid.astype(float)
    count = w.sum(axis=1)
    xs, ys = x[windows], y[windows]
    xm = (w * xs).sum(axis=1) / count
    ym = (w * ys).sum(axis=1) / count
    dx, dy = xs - xm[:, None], ys - ym[:, None]
    sxx = (w * dx * dx).sum(axis=1)
    sxy = (w * dx * dy).sum(axis=1)
    syy = (w * dy * dy).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.where(sxx > 0, sxy / sxx, np.nan)
        r2 = np.where(syy > 0, sxy * sxy / (sxx * syy), 1.0)
    slope[count < 2] = np.nan
    return slope, r2


# ---------------------------------------------------------------- gather

class _Gather:
    """Graph-local arrays of a Quagmire surface <-> one array over all mesh nodes (every rank)."""

    def __init__(self, sp):
        self.sp = sp
        self.local_gid = np.asarray(sp.lgmap_col.indices, dtype=np.int64)
        self.owned_gid = self.local_gid[sp._owned]
        self.size = int(sp.gvec.getSize())
        self.comm = sp.dm.comm.tompi4py()

    def to_global(self, graph_values):
        values = np.asarray(graph_values)[self.sp._owned]
        out = np.zeros((self.size,) + values.shape[1:], dtype=values.dtype)
        if self.comm.size == 1:
            out[self.owned_gid] = values
            return out
        for gid, vals in zip(self.comm.allgather(self.owned_gid), self.comm.allgather(values)):
            out[gid] = vals
        return out

    def to_graph(self, global_values):
        return np.asarray(global_values)[self.local_gid]

    def var_order(self, global_values):
        """Values in the row order of this rank's P1 MeshVariable arrays (owned rows)."""
        nvar = self.sp.topography.coords_nd.shape[0]
        out = np.full(nvar, np.nan)
        out[self.sp._var_index] = np.asarray(global_values)[self.owned_gid]
        return out


# ---------------------------------------------------------------- channels

class Channel(Viewable):
    """One flow path of a :class:`RiverNetwork`, from its upstream end to its downstream end.

    Arrays run downstream (index 0 is the upstream end). ``distance`` is the
    flow distance to the outlet of the basin, ``chi`` the network's
    :math:`\\chi`, ``ksn`` its regression :math:`k_{sn}` (``nan`` where undefined).
    """

    def __init__(self, network, nodes, name=""):
        self.network = network
        self.nodes = np.asarray(nodes, dtype=np.int64)
        self.name = name
        g = network
        self.xy = g.xy[self.nodes]
        self.z = g.z[self.nodes]
        self.area = g.A_values[self.nodes]
        self.distance = g.L[self.nodes]
        self.chi = g.chi_values[self.nodes]
        self.ksn = g.ksn_values[self.nodes]
        self.slope = g.S_values[self.nodes]

    def __len__(self):
        return self.nodes.size

    def __repr__(self):
        return (f"Channel({self.name!r}, {len(self)} nodes, length {self.length:.4g}, "
                f"z {self.z.min():.4g}..{self.z.max():.4g})")

    def describe(self):
        """This channel's extent, as a record in underworld3's form."""
        ksn = self.ksn[np.isfinite(self.ksn)]
        return record("channel", self.name or None, "One flow path of a river network, upstream to downstream.",
                      facts={"nodes": len(self), "length": f"{self.length:.6g}",
                             "elevation": f"{self.z.min():.6g} to {self.z.max():.6g}",
                             "chi": f"{self.chi.min():.6g} to {self.chi.max():.6g}",
                             "mean ksn": f"{ksn.mean():.6g}" if ksn.size else "undefined"})

    @property
    def length(self):
        """Length along the flow path."""
        return float(self.distance[0] - self.distance[-1])

    @property
    def distance_from_head(self):
        return self.distance[0] - self.distance

    def fit_ksn(self, start=None, stop=None):
        r"""Least-squares :math:`k_{sn} = A_0^{\theta} dz/d\chi` between two flow distances.

        ``start``/``stop``: flow distances to the outlet bounding the segment
        (defaults: the whole channel). Returns ``(ksn, R2)``.
        """
        keep = np.ones(len(self), dtype=bool)
        if start is not None:
            keep &= self.distance <= max(start, stop if stop is not None else -np.inf)
        if stop is not None:
            keep &= self.distance >= min(stop, start if start is not None else np.inf)
        slope, r2 = _window_gradient(self.chi, self.z, np.arange(len(self))[None, keep],
                                     np.ones((1, keep.sum()), dtype=bool))
        return float(slope[0]) * self.network.reference_area_value ** self.network.theta_value, float(r2[0])


# ---------------------------------------------------------------- network

class RiverNetwork(Viewable):
    r"""The river network of a :class:`quagmire3.Quagmire` surface, with :math:`\chi` and :math:`k_{sn}`.

    Parameters
    ----------
    sp : quagmire3.Quagmire
        The surface (its current topography and flow network are used).
    area_threshold : float, optional
        Channel-head drainage area :math:`A_c`. Default: 1 % of the area of
        the mesh.
    theta_ref : float
        Reference concavity :math:`\theta_{\mathrm{ref}} = m/n` (0.45 by default).
    reference_area : float
        :math:`A_0` of the :math:`\chi` integrand (1 by default).
    npoints : int
        Half-width of the regression window of ``ksn`` (in channel nodes).

    Attributes (sympy / underworld3)
    --------------------------------
    theta_ref, reference_area : underworld3 expressions
        Change them with ``network.theta_ref.sym = 0.5`` then :meth:`update`.
    A, S : sympy
        Drainage area and channel slope (``.sym[0]`` of their MeshVariables).
    ksn_local_fn : sympy
        :math:`S A^{\theta_{\mathrm{ref}}}`.
    dchi_dx_fn : sympy
        :math:`(A_0/A)^{\theta_{\mathrm{ref}}}`, the :math:`\chi` integrand.
    channel_slope, flow_distance, chi, ksn, ksn_local, strahler, channel_mask, basin : MeshVariable
        The results as fields (0 off the channels for the channel-only ones).

    Attributes (numpy, over all mesh nodes, on every rank)
    -------------------------------------------------------
    xy, z, A_values, S_values, L, receiver, root, basin_values, chi_values, ksn_values, ksn_r2,
    ksn_local_values, order, is_channel, nodal_area

    Examples
    --------
    >>> net = RiverNetwork(sp, area_threshold=1.0e6, theta_ref=0.5)
    >>> trunk = net.trunk()                 # longest channel of the largest basin
    >>> plt.plot(trunk.chi, trunk.z)
    >>> net.theta_ref.sym = 0.4; net.update()
    """

    _instances = {}

    def __init__(self, sp, area_threshold=None, theta_ref=0.45, reference_area=1.0, npoints=5):
        self.sp = sp
        mesh = sp.mesh
        count = RiverNetwork._instances.get(id(mesh), 0)
        RiverNetwork._instances[id(mesh)] = count + 1
        tag = "" if count == 0 else f"_{count}"

        def variable(name, symbol):
            return uw.discretisation.MeshVariable(name + tag, mesh, 1, degree=1, varsymbol=symbol + tag)

        self.theta_ref = uw.expression(r"\theta_{\mathrm{ref}}" + tag, theta_ref, "reference concavity m/n")
        self.reference_area = uw.expression(r"A_0" + tag, reference_area, "reference drainage area of chi")
        self.npoints = int(npoints)
        self._area_threshold = area_threshold

        self.channel_slope = variable("S_ch", r"S")
        self.flow_distance = variable("L_flow", r"L")
        self.chi = variable("chi", r"\chi")
        self.ksn = variable("ksn", r"k_{sn}")
        self.ksn_local = variable("ksn_local", r"k_{sn}^{\mathrm{loc}}")
        self.strahler = variable("strahler", r"\omega")
        self.channel_mask = variable("channel", r"\mathcal{C}")
        self.basin = variable("basin", r"\mathcal{B}")

        self.A = sp.upstream_area.sym[0]
        self.S = self.channel_slope.sym[0]
        self.ksn_local_fn = self.S * self.A ** self.theta_ref
        self.dchi_dx_fn = (self.reference_area / self.A) ** self.theta_ref

        self._gather = _Gather(sp)
        self.update()

    def describe(self):
        """What the network holds and how chi and ksn are defined, as a record in underworld3's form."""
        theta = r"\theta_{\mathrm{ref}}"
        return record(
            "river network", None, "The river network of the surface, with flow distance, chi and ksn.",
            facts={"channel nodes": f"{int(self.is_channel.sum())} (drainage area at least A_c)",
                   "basins": int(self.basin_sinks.size),
                   "outlets, heads, confluences": f"{self.outlets().size}, {self.heads().size}, "
                                                  f"{self.confluences().size}",
                   "longest flow distance": f"{self.L.max():.6g}",
                   "ksn regression": f"over {2 * self.npoints + 1} channel nodes"},
            forms={"chi": form(r"\chi(x)", rf"\int_{{x_b}}^{{x}} \left(\frac{{A_0}}{{A(x')}}\right)^{{{theta}}} dx'",
                               "chi(x) = integral from the outlet x_b to x of (A_0 / A)^theta_ref dx",
                               "Perron & Royden (2013)"),
                   "ksn": form("z", rf"z_b + k_{{sn}} A_0^{{-{theta}}} \chi", "z = z_b + ksn A_0^-theta_ref chi",
                               "ksn: the slope of z against chi, by regression along each channel"),
                   "ksn_local": form(r"k_{sn}^{\mathrm{loc}}", rf"S \, A^{{{theta}}}", "ksn_local = S A^theta_ref")},
            terms=[term("theta_ref", self.theta_ref, "reference concavity m/n", theta),
                   term("reference_area", self.reference_area, "reference drainage area of chi", "A_0"),
                   term("area_threshold", self.area_threshold, "channel-head drainage area", "A_c")])

    # ------------------------------------------------------------- values

    @property
    def theta_value(self):
        return float(sympy.sympify(self.theta_ref.sym))

    @property
    def reference_area_value(self):
        return float(sympy.sympify(self.reference_area.sym))

    @property
    def area_threshold(self):
        return self._area_threshold

    @area_threshold.setter
    def area_threshold(self, value):
        self._area_threshold = value
        self._classify()
        self._write_channel_fields()

    def _evaluate(self, fn):
        """A sympy expression at the graph nodes, gathered over the mesh."""
        return self._gather.to_global(self.sp._graph_values(fn))

    def update(self):
        """Recompute everything from the current topography of ``sp``. Collective."""
        sp, g = self.sp, self._gather
        nodes_local = np.arange(sp.npoints)
        receiver_local = np.asarray(sp.down_neighbour[1], dtype=np.int64).copy()
        # outflow nodes are where the rivers leave the surface: make them sinks (on a flat
        # boundary the steepest neighbour of an outflow node may be the next boundary node)
        outflow_local = ~np.asarray(sp.bmask)
        receiver_local[outflow_local] = nodes_local[outflow_local]
        d_local = np.where(receiver_local != nodes_local, sp._down_distance(0), 0.0)

        self.receiver = g.to_global(g.local_gid[receiver_local])
        self.d = g.to_global(d_local)
        coords = g.to_global(np.asarray(sp.coords))
        self.coords = coords
        if coords.shape[1] == 3:
            radius = np.linalg.norm(coords, axis=1)
            self.xy = np.column_stack([np.degrees(np.arctan2(coords[:, 1], coords[:, 0])),
                                       np.degrees(np.arcsin(np.clip(coords[:, 2] / radius, -1, 1)))])
        else:
            self.xy = coords
        self.z = g.to_global(sp._graph_values(sp.topography))
        self.nodal_area = g.to_global(sp.area)
        self.outflow = g.to_global(~np.asarray(sp.bmask)).astype(bool)

        S_local = sp.downstream_slope("steepest")
        sp._write_variable(self.channel_slope, S_local)
        self.S_values = g.to_global(S_local)
        self.A_values = self._evaluate(self.A)

        self.root = tree_root(self.receiver)
        self.L = tree_integral(self.receiver, self.d)
        self.hops = tree_integral(self.receiver, (self.receiver != np.arange(self.receiver.size)).astype(float))
        self._label_basins()
        self._classify()
        self._compute_chi()
        self._write_fields()
        return self

    def _compute_chi(self):
        increment = self.d * self._evaluate(self.dchi_dx_fn)
        self.chi_values = tree_integral(self.receiver, increment)
        self.ksn_local_values = self._evaluate(self.ksn_local_fn)
        self.ksn_values, self.ksn_r2 = self.gradient("ksn")

    def _label_basins(self):
        """Basin labels 0, 1, ... by decreasing area of the sink each node drains to (-1: none)."""
        sinks, inverse = np.unique(self.root, return_inverse=True)
        area = np.bincount(inverse, weights=self.nodal_area)
        rank = np.empty(sinks.size, dtype=np.int64)
        rank[np.argsort(-area, kind="stable")] = np.arange(sinks.size)
        self.basin_values = np.where(self.root >= 0, rank[inverse], -1)
        self.basin_sinks = sinks[np.argsort(-area, kind="stable")]
        self.basin_areas = np.sort(area)[::-1]

    def _classify(self):
        """Channel nodes, heads, confluences and Strahler order."""
        n = self.receiver.size
        nodes = np.arange(n)
        threshold = self._area_threshold
        if threshold is None:
            threshold = 0.01 * self.nodal_area.sum()
            self._area_threshold = threshold
        self.is_channel = self.A_values >= threshold
        donor = self.is_channel & (self.receiver != nodes)
        self.n_donors = np.bincount(self.receiver[donor], minlength=n)

        # main-stem donor: the channel donor with the largest drainage area
        upstream = nodes.copy()
        donors = nodes[donor]
        if donors.size:
            order = np.lexsort((self.A_values[donors], self.receiver[donors]))
            donors = donors[order]
            rec = self.receiver[donors]
            last = np.r_[rec[1:] != rec[:-1], True]
            upstream[rec[last]] = donors[last]
        self.upstream_main = upstream

        # Strahler order, level by level from the heads (all donors of a node are one hop above it)
        order = np.zeros(n, dtype=np.int64)
        best = np.zeros(n, dtype=np.int64)
        count = np.zeros(n, dtype=np.int64)
        hops = self.hops.astype(np.int64)
        channel = nodes[self.is_channel]
        levels = np.argsort(-hops[channel], kind="stable")
        channel = channel[levels]
        bounds = np.flatnonzero(np.diff(hops[channel])) + 1
        for group in np.split(channel, bounds):
            o = np.where(count[group] >= 2, best[group] + 1, np.maximum(best[group], 1))
            order[group] = o
            rec = self.receiver[group]
            move = rec != group
            rec, o = rec[move], o[move]
            np.maximum.at(best, rec, o)
            np.add.at(count, rec, (o == best[rec]).astype(np.int64))
        self.order = order

    def gradient(self, kind="ksn", npoints=None):
        r"""Regression gradient on the channel nodes (landspy ``calculateGradients``).

        ``kind="ksn"``: :math:`A_0^{\theta} dz/d\chi`; ``kind="slope"``:
        :math:`-dz/dL`. The window is ``2 npoints + 1`` nodes: ``npoints``
        down the receivers and ``npoints`` up the main-stem donors (fewer at
        heads and outlets). Returns ``(values, R2)`` over all mesh nodes
        (``nan`` off the channels).
        """
        npoints = self.npoints if npoints is None else int(npoints)
        channel = np.flatnonzero(self.is_channel)
        columns = [channel]
        valid = [np.ones(channel.size, dtype=bool)]
        down, up = channel.copy(), channel.copy()
        down_ok = np.ones(channel.size, dtype=bool)
        up_ok = np.ones(channel.size, dtype=bool)
        for _ in range(npoints):
            nxt = self.receiver[down]
            down_ok &= nxt != down
            down = nxt
            columns.append(down)
            valid.append(down_ok.copy())
            nxt = self.upstream_main[up]
            up_ok &= nxt != up
            up = nxt
            columns.insert(0, up)
            valid.insert(0, up_ok.copy())
        windows = np.stack(columns, axis=1)
        mask = np.stack(valid, axis=1)
        x = self.chi_values if kind == "ksn" else self.L
        slope, r2 = _window_gradient(x, self.z, windows, mask)
        values = np.full(self.receiver.size, np.nan)
        r2_all = np.full(self.receiver.size, np.nan)
        if kind == "ksn":
            values[channel] = slope * self.reference_area_value ** self.theta_value
        else:
            values[channel] = slope
        r2_all[channel] = r2
        return values, r2_all

    def _write_fields(self):
        sp, g = self.sp, self._gather
        sp._write_variable(self.flow_distance, g.to_graph(self.L))
        sp._write_variable(self.chi, g.to_graph(self.chi_values))
        sp._write_variable(self.ksn_local, g.to_graph(self.ksn_local_values))
        sp._write_variable(self.basin, g.to_graph(self.basin_values.astype(float)))
        self._write_channel_fields()

    def _write_channel_fields(self):
        sp, g = self.sp, self._gather
        sp._write_variable(self.ksn, g.to_graph(np.nan_to_num(np.where(self.is_channel, self.ksn_values, 0.0))))
        sp._write_variable(self.strahler, g.to_graph(self.order.astype(float)))
        sp._write_variable(self.channel_mask, g.to_graph(self.is_channel.astype(float)))

    # ------------------------------------------------------------- points

    def heads(self):
        """Channel heads: channel nodes with no channel upstream."""
        return np.flatnonzero(self.is_channel & (self.n_donors == 0))

    def confluences(self):
        """Channel nodes where two or more channels join."""
        return np.flatnonzero(self.is_channel & (self.n_donors >= 2))

    def outlets(self):
        """Sinks of the channel network (outflow nodes or pits that receive a channel)."""
        nodes = np.arange(self.receiver.size)
        return np.flatnonzero(self.is_channel & (self.receiver == nodes))

    def nearest_node(self, point, channel=True):
        """The (channel) node nearest to ``point`` (x, y; or lon, lat on a sphere)."""
        candidates = np.flatnonzero(self.is_channel) if channel else np.arange(self.receiver.size)
        dist = np.linalg.norm(self.xy[candidates] - np.asarray(point, dtype=float)[None, :], axis=1)
        return int(candidates[np.argmin(dist)])

    def basin_of(self, node):
        return int(self.basin_values[node])

    # ------------------------------------------------------------- channels

    def path(self, node, mouth=None):
        """Nodes from ``node`` down the receivers to ``mouth`` (default: the sink)."""
        nodes = [int(node)]
        while True:
            nxt = int(self.receiver[nodes[-1]])
            if nxt == nodes[-1] or nodes[-1] == mouth:
                return np.array(nodes)
            nodes.append(nxt)

    def channel(self, head, mouth=None, name=""):
        """The :class:`Channel` from ``head`` (a node, or a point snapped to the channels) down to ``mouth``."""
        if not np.isscalar(head):
            head = self.nearest_node(head)
        if mouth is not None and not np.isscalar(mouth):
            mouth = self.nearest_node(mouth)
        return Channel(self, self.path(head, mouth), name=name)

    def trunk(self, basin=0):
        """The longest channel (main stem) of a basin (0: the largest basin)."""
        heads = self.heads()
        heads = heads[self.basin_values[heads] == basin]
        if heads.size == 0:
            raise ValueError(f"basin {basin} has no channel heads")
        return self.channel(heads[np.argmax(self.L[heads])], name=f"trunk {basin}")

    def streams(self, basin=None, min_length=0.0):
        """Channels of a basin (or of all), each from a head to where it joins one already listed.

        Heads are taken by decreasing flow distance, so the first channel of a
        basin is its trunk and each tributary ends at its confluence (that node
        included, so the lines connect).
        """
        heads = self.heads()
        if basin is not None:
            heads = heads[self.basin_values[heads] == basin]
        heads = heads[np.argsort(-self.L[heads], kind="stable")]
        seen = np.zeros(self.receiver.size, dtype=bool)
        result = []
        for head in heads:
            nodes = [int(head)]
            while not seen[nodes[-1]]:
                seen[nodes[-1]] = True
                nxt = int(self.receiver[nodes[-1]])
                if nxt == nodes[-1]:
                    break
                nodes.append(nxt)
            ch = Channel(self, nodes, name=f"head {head}")
            if ch.length >= min_length:
                result.append(ch)
        return result

    def channel_nodes(self, basin=None):
        keep = self.is_channel.copy()
        if basin is not None:
            keep &= self.basin_values == basin
        return np.flatnonzero(keep)

    # ------------------------------------------------------------- analyses

    def chi_for(self, theta):
        """:math:`\\chi` over all nodes for another :math:`\\theta_{\\mathrm{ref}}` (fields unchanged)."""
        old = self.theta_ref.sym
        self.theta_ref.sym = theta
        try:
            increment = self.d * self._evaluate(self.dchi_dx_fn)
        finally:
            self.theta_ref.sym = old
        return tree_integral(self.receiver, increment)

    def theta_sensitivity(self, thetas=None, basin=0):
        r"""Collinearity of :math:`z(\chi)` against :math:`\theta_{\mathrm{ref}}`.

        For each :math:`\theta` the channel nodes of the basin are fitted with
        :math:`z = z_b + k\,\chi` (:math:`z_b` the outlet height); the best
        :math:`\theta` maximises :math:`R^2` (landspy
        ``chiSensitivityAnalysis``). Returns ``(thetas, R2, best_theta)``.
        """
        thetas = np.arange(0.2, 0.81, 0.01) if thetas is None else np.asarray(thetas, dtype=float)
        nodes = self.channel_nodes(basin)
        zb = self.z[self.basin_sinks[basin]] if basin is not None else 0.0
        dz = self.z[nodes] - zb
        r2 = np.empty(thetas.size)
        for k, theta in enumerate(thetas):
            chi = self.chi_for(theta)[nodes]
            slope = np.dot(chi, dz) / np.dot(chi, chi)
            residual = dz - slope * chi
            r2[k] = 1.0 - np.dot(residual, residual) / np.dot(dz - dz.mean(), dz - dz.mean())
        return thetas, r2, float(thetas[np.argmax(r2)])

    def slope_area(self, basin=None, bins=20):
        r"""Binned slope–area data of the channel nodes and the fit :math:`S = k_s A^{-\theta}`.

        Returns a dict with the node values (``A``, ``S``), the log-binned
        medians (``A_bin``, ``S_bin``) and the fitted ``ks`` and ``theta``
        (fitted to the nodes).
        """
        nodes = self.channel_nodes(basin)
        A, S = self.A_values[nodes], self.S_values[nodes]
        keep = (A > 0) & (S > 0)
        A, S = A[keep], S[keep]
        p = np.polyfit(np.log10(A), np.log10(S), 1)
        edges = np.logspace(np.log10(A.min()), np.log10(A.max()) * (1 + 1e-12), bins + 1)
        which = np.digitize(A, edges) - 1
        A_bin = np.array([np.median(A[which == k]) for k in range(bins) if np.any(which == k)])
        S_bin = np.array([np.median(S[which == k]) for k in range(bins) if np.any(which == k)])
        return {"A": A, "S": S, "A_bin": A_bin, "S_bin": S_bin, "theta": -p[0], "ks": 10 ** p[1]}

    def nodal(self, global_values):
        """A network array in the row order of the P1 MeshVariables (for plotting with ``sp.topography.coords``)."""
        return self._gather.var_order(global_values)
