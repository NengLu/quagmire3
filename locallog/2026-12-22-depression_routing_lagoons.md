# Lagoons and depressions: outflow masks and least-cost depression routing (2026-12-22)

## Why
Stream extraction near the coastal lagoons (Meroo, Termeil, third site; `Claude outputs/groundwater/`):
quagmire3 drew straight lines across the flats behind the lagoons, and running r.watershed on the
quagmire3-filled DEM confirmed that the fill is the cause. `low_points_swamp_fill` raises a depression to
a cone centred on its spill point (and a priority-flood fill flattens it), which erases the creek bed.

## Changes (`src/quagmire3/flow.py`)
- `Quagmire(..., outflow_mask=None, depression_routing=None)`: two new options, both off by default
  (existing behaviour unchanged).
- `sp.set_outflow_mask(fn)`: nodes where `fn > 0.5` become sinks (outflow nodes, `mask = 0`), like the sea
  below `base_level`. For lagoons and lakes: rivers end at the shore and the water body is not filled.
  The outflow boundaries are kept separately (`_edge_mask`), so the mask can be changed or removed.
- `depression_routing="least_cost"`: a priority flood from all outflow nodes (outflow boundaries, the
  outflow mask, the sea), keyed by (water level, original height). Each node's parent is the node it was
  reached from; its water level is the higher of its height and the parent's level.
  - Nodes under water (level > height) and nodes with no lower neighbour drain to their parent: along
    the lowest route of the unfilled surface to the spill point (the creek bed), as r.watershed does.
  - The other nodes keep steepest descent (N receivers), chosen on the water level, so nothing
    drains back into a depression except through it. No cycles: along every receiver the level never
    rises, and at equal level parents were taken earlier.
  - The heights are not changed (no fill); `sp.water_level` and `sp.depression_nodes` hold the result.
  - The search is serial: in parallel the graph is gathered on rank 0 and the parents scattered back.
    It runs at every rebuild (Python heapq, roughly 1-2 s per 10^5 nodes).
- Sinks (outflow mask, sea) are applied after the depression routing.

## Tests
- `tests/test_flow.py`: `test_least_cost_routing_follows_the_bed_through_a_depression` (a valley dammed by a
  berm with a winding bed: no pits, all area leaves, heights unchanged; the trunk stays within 0.019 of the
  bed against 0.094 for repeated swamp fills) and `test_an_outflow_mask_is_a_sink`.
- Whole suite 116 passed (serial); test_flow + test_mesh 38 passed + 1 skipped on 2 ranks.

## Not done
- Rerunning the three-site comparison: the DEMs, observed streams, lagoon polygons and the comparison
  script are not in a connected folder. To use it: build the surface as before, then
  `sp = Quagmire(mesh, downhill_neighbours=1, depression_routing="least_cost")`,
  `sp.set_outflow_mask(inside_lagoon)` (1 inside the lagoon / sea polygons, 0 elsewhere), set the
  unfilled topography, and do not call the swamp or priority-flood fill.
- Flat-surface gradients (Garbrecht & Martz / Barnes 2014) and breaching of road embankments: on
  perfectly flat ground the least-cost order is by insertion, which is still close to straight.
