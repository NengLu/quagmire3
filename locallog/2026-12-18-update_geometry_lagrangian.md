# Lagrangian surfaces: `Quagmire.update_geometry` (2026-12-18)

## Why
The thin-sheet + quagmire3 example (`env/Claude outputs/tvs/`) got a second version in which both
meshes move with the crust (as in Stüwe et al. 2008 / Houseman & England 1986). quagmire3 computed
its geometry (nodal areas, neighbour distances, RBF weights) once, assuming a fixed mesh.

## Change
- `src/quagmire3/flow.py`: new `Quagmire.update_geometry()` (collective).
  - Reads the vertex positions of the moved mesh (`mesh.X.coords`), filling the overlap vertices
    of the node graph from their owners.
  - Resets the `MeshTopology` caches (lumped area, triangle geometry), recomputes the neighbour
    distances, nodal areas (`nodal_area` written), the RBF weights and `delta`, then rebuilds the flow network.
  - Keeps the node graph and the tie key (the network does not flicker as nodes move).
  - Usage: mark the mesh's variables `RemeshPolicy.CARRY`, `mesh.deform(new_coords)`, `sp.update_geometry()`.
- `tests/test_mesh.py`: `test_update_geometry_matches_a_surface_built_on_the_moved_mesh`
  (heights carried exactly; area, delta, upstream area and slope equal those of a surface built on the
  moved mesh). 15 passed in serial; 14 + 1 skipped on 2 ranks. test_flow / test_import /
  test_surface_processes: 68 passed.
- `README.md`: a bullet in the Coupling section.

## The example (in `tvs/`, not in this repo)
`Ex-ThinSheet-Quagmire-Indentation-Lagrangian.py` (+ .ipynb, .png); the first, Eulerian version is kept.
- Power-law sheet, n = 3 (`eta = B/2 * E_II^(1/n-1)`, `E_II = sheet.Unknowns.Einv2`), Picard then Newton.
- Ar = 1 (not 0.25: Stüwe et al. Eq. 4 scales S by S0 = 35 km, as we do, so their Ar = 1 is our Ar = 1;
  Ar = 0.25 gave s = 3.7, i.e. 130 km crust, at 0.25 W).
- Both meshes Lagrangian: `s *= exp(-dt div u)`, `h += s (exp(-dt div u) - 1)`, meshes moved by `dt u`.
- Run to 0.25 W of convergence (50 steps, ~2 min serial). Result: s up to 2.43, h up to 1.4 H0, crust
  volume 1.0000 -> 0.9924 against 0.0072 exported by the rivers; smallest triangle quality 0.11 (sheet)
  and 0.17 (surface). 10 steps on 2 ranks agree with serial.
