# Depressions, flats, embankments and lagoons in quagmire3

How quagmire3 routes water where the ground gives no downhill way out: closed depressions, exactly flat
ground, road embankments without culverts, and water bodies such as coastal lagoons.

**Background.** Stream extraction behind the coastal lagoons of Meroo and Termeil (see
`Claude outputs/groundwater/QGIS_vs_quagmire3_streams.md`) drew straight lines across the flats. QGIS
(`r.watershed`) followed the creeks there. Running `r.watershed` on quagmire3's filled DEM showed that
the fill was the cause.

The four treatments below are in `src/quagmire3/flow.py`. The tutorial is
`examples/1_Tutorials/T2.3-Depressions-and-Lagoons.ipynb`, and the figures come from
`docs/figures/make_depression_figures.py`.

| Method | Call | Changes heights? | Use it for |
|---|---|---|---|
| Swamp fill (Quagmire) | `sp.low_points_swamp_fill()` | yes, raises | the original Quagmire behaviour |
| Least-cost routing | `Quagmire(..., depression_routing="least_cost")` | no | every depression: water follows the real bed |
| Flat gradients | `flat_routing="gradients"` (the default with least-cost routing) | no | ground that is *exactly* flat |
| Breaching | `sp.breach_depressions(max_depth, max_length)` | yes, lowers along cuts | narrow, low barriers such as embankments and LiDAR artefacts |
| Outflow mask | `Quagmire(..., outflow_mask=m)` or `sp.set_outflow_mask(m)` | no | lagoons, lakes, the sea |

![Four treatments of a dammed valley](figures/depression_methods.png)

**Figure 1.** One winding valley (the creek bed, red dashed) is dammed by a barrier (dotted). The barrier's crest is lowest (▼) away from the creek. Each column treats the valley one way.
- **Top row:** plan view, with the river network in blue (line width grows with upstream area).
- **Bottom row:** the profile along the creek bed, from the outlet at the left.

---

## 1. Swamp fill (the original behaviour)

The fill finds each pit's catchment and that catchment's spill point, the lowest node on its rim. It then raises the
catchment to

$$h \leftarrow \max\left(h,\; h_\text{spill} + \frac{g}{\delta}\,|\mathbf x - \mathbf x_\text{spill}|\right),$$

which is a cone centred on the spill point, with a tiny slope $g/\delta$.

**What goes wrong (Figure 1a):**
- **The creek bed is buried.** Every node in the depression drains in a straight line to the spill point, wherever the bed runs. Here the trunk leaves the bed and heads for ▼.
- **Pits can be left behind.** One pass fills each catchment to its own spill point. If that point spills into another closed catchment, a new pit appears, so the fill must be repeated, and on rough ground it may never finish. In Ex13, 30 passes left 4–15 pits, and those pits captured almost all the flow.

## 2. Least-cost routing (`depression_routing="least_cost"`)

This is the search of GRASS `r.watershed` (Ehlschlaeger 1989), combined with the water level of priority-flood (Barnes et al. 2014).

**The search:**
1. Start at the *outflow nodes*: the outflow boundaries, the outflow mask (§5), and the sea below `base_level`.
2. Repeatedly take the waiting node with the lowest **water level**. At equal level (inside one depression or on one flat), take the one with the lowest **original height**. Remaining ties go in position order, so the result is the same on any number of ranks.
3. Each neighbour not yet reached is reached from the node just taken. That node becomes its **parent**, and its water level is `max(own height, parent's level)`.

**The routing:**
- **Nodes under water** (water level above the ground) **and nodes with no lower neighbour** drain to their parent.
- **Every other node** keeps steepest descent (or N receivers), chosen on the water level.

**Why it follows the bed.** Inside a depression the search takes the lowest cells first. It runs down the bed from the spill point, so the parent path from any node back to the spill point is the lowest route of the *unfilled* surface (Figure 1b). The heights are not changed. `sp.water_level` and `sp.depression_nodes` show where water would stand (Figure 1b, bottom).

**No loops:**
- Along every receiver the water level never rises.
- At equal level, a parent was always taken before its child.

**Its limit.** Water ponded behind a barrier still leaves over the barrier's lowest point (▼), wherever that is. With a road and no culvert, that is not where the creek crosses: in Figure 1b the trunk follows the bed into the pond, then runs along the barrier to ▼. Breaching (§4) fixes this.

## 3. Flat gradients (`flat_routing="gradients"`)

On ground that is *exactly* flat (a hydro-flattened water surface, a filled patch, a road surface), there is no bed for the least-cost search to follow. Its parent paths there follow the order in which it reached the nodes, which gives parallel or zig-zag lines (Figure 2d).

![Flat gradients](figures/flat_gradients.png)

**Figure 2.** An exactly flat floor (dotted) inside hills, with one narrow outlet on the left.

**The construction** (Garbrecht & Martz 1997; Barnes, Lehman & Mulla 2014). Among the nodes that use least-cost routing, each connected patch of equal height (within `flat_tolerance`, at least two nodes) gets its own gradient:
- **towards (a):** the distance, along mesh edges, to the patch's **outlets**. These are its nodes whose least-cost parent lies outside the patch.
- **away (b):** the largest distance from the higher ground around the patch, minus the node's own distance from it. It is high at the rim and 0 in the middle.
- **value (c):** `2 × towards + away`. Each node that is not an outlet drains to the neighbour in the patch with the steepest fall of this value. Outlets keep their parent.

**Why every patch drains.**
- Along the shortest path to an outlet, `towards` falls by the length of each edge.
- `away` changes by at most that length.
- So the neighbour on that path always has a lower value, and there are no traps.

The flow gathers along the middle of the flat and leaves through the outlet (c). Without the gradients it runs in parallel diagonal lines and collects at the floor's edge (d). In the tests, the streams on the floor lie 0.03 from its middle with gradients and 0.16 without.

**Safety net.** A route through a patch and back into it could in principle close a loop. Any node that would lead into a loop is reset to its parent; parents alone never loop.

**Settings.** `flat_routing=None` gives plain least-cost routing. `flat_tolerance` (default 0) sets how close two heights must be to count as equal. Raise it slightly for DEMs stored with rounding noise.

## 4. Breaching (`sp.breach_depressions(max_depth, max_length)`)

This is least-cost breaching (Lindsay 2016). Unlike the routing, it **changes the heights, but only lowers them** along the cuts.

**For each pit, lowest first, using the heights left by earlier cuts:**
1. Run a Dijkstra search from the pit to the first node that is lower than the pit, or is an outflow node. Entering a node costs its **height above the pit × the edge length**: roughly the volume of a cut one unit wide. The cheapest path therefore crosses a barrier where it is narrow and low, and runs along low ground (the bed) on either side.
2. Lower the path to a steady fall from the pit to that node.
3. **Limits:**
   - nodes more than `max_depth` above the pit are not used;
   - a path whose length above the pit exceeds `max_length` is not used;
   - a cut deeper than `max_depth` after the steady fall is refused.

   A pit that needs a bigger cut is left to the routing.

It returns `{"breached", "left", "largest_cut", "lowered"}`.

**Result.** In Figure 1c the barrier is cut where the creek meets it (magenta: nodes lowered by more than 0.05), and the trunk stays in its bed. In Ex13, a road across the coastal plain, with its lowest crest 0.7 km from the creek, moved the trunk 0.47 km off the bed with routing alone. With breaching it stays within 0.007 km.

**Choosing the limits.**
- `max_depth`: about the height of the embankments you expect, a few metres.
- `max_length`: comfortably more than an embankment's width. The length counts every node the cut lowers, including the stretches of bed on either side that lie above the pit. A limit set too tight leaves the road uncut.
- With no limits, every pit is breached, real lakes included.

## 5. Outflow mask (`set_outflow_mask`)

Nodes where the mask is above 0.5 become sinks, like the sea below `base_level`.
- **Rivers end at the shore** of a lagoon or lake (Figure 1d). The water body is not filled or routed across, and there is no erosion inside it (`mask` = 0).
- **Without it,** a lagoon closed by its beach berm (an ICOLL) turns the lagoon and every low flat behind the berm into one depression. With it, only the low ground that does not drain to the lagoon is left to treat: in Ex13 the area handled as depressions shrank from about 9,700 nodes to 4,400.
- Take the mask from water-body polygons, not from a height threshold, which would also catch low land. `set_outflow_mask(0.0)` removes it.

## 6. A recipe for coastal DEMs

```python
sp = Quagmire(mesh, downhill_neighbours=1, depression_routing="least_cost")   # flat gradients by default
sp.set_topography(dem_unfilled)                       # no swamp or priority-flood fill
sp.set_outflow_mask(inside_lagoon_or_sea)             # 1 inside water-body polygons
report = sp.breach_depressions(max_depth=3.0, max_length=200.0)   # in DEM units: metres
area = sp.upstream_area                               # streams: area above a threshold
```

**Order matters.** Set the outflow mask first, so the lagoon is not breached, then breach the barriers, then let the routing handle what is left. Breaching rebuilds the network itself.

## 7. Cost and parallel runs

- **Where it runs.** The search, the flat gradients and the breaching are serial. In parallel, the node graph is gathered on rank 0 and the result is scattered back.
- **Speed.** The search and flat gradients rerun at every network rebuild, at roughly 1–2 s per 10⁵ nodes. That is right for extracting a network, but slow inside a long landscape-evolution run. Breaching is run once, on demand.
- **Same answer on any partition.** Results do not depend on the partition, because ties go by position. The tests run on 1 and 2 ranks.

## 8. Tests and tutorial

`tests/test_flow.py`:
- `test_least_cost_routing_follows_the_bed_through_a_depression`: no pit is left, all area leaves, heights are unchanged, and the trunk stays 5× closer to the bed than with swamp fill.
- `test_an_outflow_mask_is_a_sink`.
- `test_flat_gradients_gather_the_flow_along_the_middle_of_a_flat`.
- `test_breaching_cuts_an_embankment_where_the_valley_crosses_it`: the cut is made where the valley crosses, and a depth limit keeps the embankment.

`examples/1_Tutorials/T2.3-Depressions-and-Lagoons.ipynb` is a coastal catchment with a road, a lagoon and a beach berm, treated five ways. Trunk distance from the creek bed across the plain:

| Case | Distance |
|---|---|
| Swamp fill | 0.575 km |
| Least-cost routing + flat gradients | 0.467 km |
| + lagoon outflow mask | 0.466 km |
| + breaching | 0.007 km |

## References

- Barnes, R., Lehman, C., Mulla, D. (2014a). Priority-flood: an optimal depression-filling and watershed-labeling algorithm. *Computers & Geosciences* 62, 117–127.
- Barnes, R., Lehman, C., Mulla, D. (2014b). An efficient assignment of drainage direction over flat surfaces in raster digital elevation models. *Computers & Geosciences* 62, 128–135.
- Ehlschlaeger, C. (1989). Using the A^T search algorithm to develop hydrologic models from digital elevation data. *Proc. Int. Geographic Information Systems Symposium*, 275–281.
- Garbrecht, J., Martz, L. W. (1997). The assignment of drainage direction over flat surfaces in raster digital elevation models. *Journal of Hydrology* 193, 204–213.
- Lindsay, J. B. (2016). Efficient hybrid breaching-filling sink removal methods for flow path enforcement in digital elevation models. *Hydrological Processes* 30, 846–857.
