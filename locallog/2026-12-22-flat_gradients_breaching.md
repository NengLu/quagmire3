# Flat gradients and breaching (2026-12-22)

Follows `2026-12-22-depression_routing_lagoons.md`: the two remaining suggestions of
`Claude outputs/groundwater/QGIS_vs_quagmire3_streams.md`.

## Changes (`src/quagmire3/flow.py`)
- `Quagmire(..., flat_routing="gradients", flat_tolerance=0.0)` (used with `depression_routing="least_cost"`).
  - Among the nodes that drain along the least-cost route (in a depression, or with no lower neighbour),
    patches of exactly equal height (within `flat_tolerance`, two nodes or more) drain instead down the
    patch's own gradient `2 * towards + away` (Barnes, Lehman & Mulla 2014; Garbrecht & Martz 1997):
    `towards` = distance (Dijkstra, edge lengths) to the patch's outlets (its nodes whose least-cost
    parent is outside the patch), `away` = largest distance from higher ground minus the distance from it.
    The neighbour on the shortest path to an outlet always has a lower value, so every patch drains, its
    flow gathered along its middle. Outlets keep their parent.
  - A route that could close a loop (through a patch and back into it) is reset to the parent (pointer
    doubling check); parents alone have no loops.
  - `flat_routing=None` gives the previous behaviour (parents only).
- `sp.breach_depressions(max_depth=None, max_length=None)`: least-cost breaching (Lindsay 2016).
  - Each pit (no lower neighbour, not an outflow), lowest first: Dijkstra to the first node lower than the
    pit or an outflow node, entering a node costing (height above the pit) x (edge length); nodes higher than
    `max_depth` above the pit, and paths whose length above the pit exceeds `max_length`, are not used.
  - The path is lowered to a steady fall from the pit to the target; a cut deeper than `max_depth` after
    that is refused. Heights are only lowered. Returns `breached`, `left`, `largest_cut`, `lowered`.
- Shared helpers: `_gathered_graph` (the whole graph on rank 0 by global id), `_local_index`,
  `_outflow_seeds`; module functions `_priority_flood`, `_ponded_routes`, `_nodes_into_loops`, `_breach`.
  Ties are taken in the order of a position key, so results do not depend on the partition (checked:
  breaching gives the same counts and network on 1 and 2 ranks).

## Tests (`tests/test_flow.py`)
- `test_flat_gradients_gather_the_flow_along_the_middle_of_a_flat`: an exactly flat floor with one narrow
  outlet; mean distance of the streams from the floor's middle 0.03 with gradients against 0.16 without.
- `test_breaching_cuts_an_embankment_where_the_valley_crosses_it`: unbreached, the trunk crosses an
  embankment at its lowest crest point (y = 0.1); breached, where the valley does (y = 0.5), with heights only
  lowered and nothing ponded; with `max_depth=0.2` the embankment stays.
- test_flow 26 passed (serial and 2 ranks). Whole suite without test_coupling: 137 passed, 1 failed
  (test_import's `underworld3.coupling.lem` check, as before; test_coupling cannot be collected in the test
  environment for the same reason).

## Tutorial
`examples/Tutorial/Ex13-Depressions-and-Lagoons.ipynb` now has a road embankment across the plain (no
culvert) and a fifth case, breaching the road (`max_depth=3`, `max_length=0.5`). Trunk distance from the
creek bed across the plain: swamp fill 0.575 km, least-cost + flat gradients 0.467, + lagoon outflow 0.466
(the road ponds the creek, which leaves over the road's lowest point at y = 0.19 km), + breaching 0.007
(the road is cut where the creek crosses it, y = 0.88 km).

## Not ported
These changes are in gitquagmire3 only; `coupling/quagmire3` has the least-cost routing and outflow mask
but not the flat gradients or breaching.
