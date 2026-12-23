# Coupling uw3 tectonics with surface processes

The coupling now lives in underworld3 (`underworld3.coupling.lem`), and these examples run quagmire3
through it. `quagmire3.coupling`, where it started, keeps its old names as deprecated aliases of underworld3's.

| File | What it shows |
|---|---|
| `T4.1-Box-StickyAir-Coupling.py` / `.ipynb` | 3-D box. Stokes with a crust under sticky air and a buoyant body at depth, coupled every step with quagmire3: stream-power erosion, Yuan et al. deposition and hillslope diffusion on a 2-D mesh about 3× finer. Figures go to `output_coupling_ex1/`. |
| `T4.2-Sphere-StickyAir-Coupling.py` / `.ipynb` | The same on a planet: a spherical shell with sticky air, and quagmire3 on a `SphericalManifold` with sea level as the base level. The buoyancy of rock and air comes from the SP surface written onto the Stokes mesh (the `LevelSet` feedback), because sparse particles in a thin sticky-air layer drive spurious convection at this resolution. Particles still record rock, air and sediment. Figures go to `output_coupling_ex2/`. |
| `../../../tests/test_coupling.py` | Tests A–H (below), run through the `quagmire3.coupling` aliases. |

Run the examples with `mpiexec -n 4 python T4.1-Box-StickyAir-Coupling.py`. Optional environment variables:

- `EX_RES=16,8,10`: Stokes elements in the box;
- `EX_SHELL_CELL=0.12`, `EX_SP_CELL=0.05`: mesh sizes in the shell;
- `EX_STEPS`: number of steps.

## Gallery

| Example | Typical figures |
|---|---|
| **[Coupling design](../../../docs/coupling/Coupling_figures.md)**<br>How the Stokes mesh and the quagmire3 surface exchange velocity and topography, and the two resolutions. From `docs/coupling/` (the example runs write their own figures to `output_coupling_ex*/`, which are not kept in the repository). | <img src="figures/T4_coupling_architecture.png" width="430"> <img src="figures/T4_coupling_resolutions.png" width="430"> |

## The pieces

```python
from underworld3.coupling.lem import LEMCoupler, StickyAir, ALE, LevelSet
from underworld3.coupling.lem.backends.quagmire3 import QuagmireModel

lem = QuagmireModel(sp, erosion, kappa=kappa, geometry="box")   # or "sphere", radius=R0
coupler = LEMCoupler(mesh, v, lem, every=1,               # or feedback=ALE()
                     feedback=StickyAir(swarm, material, air_index=AIR, sediment_index=SEDIMENT))
for step in range(n_steps):
    stokes.solve()
    swarm.advection(v.sym, dt)
    coupler.step(dt)          # collective: call it on every rank after every Stokes step
```

- **`QuagmireModel`** wraps `quagmire3.Quagmire` and its erosion model.
  - `move(v_h, U, dt)`: semi-Lagrangian advection, with departure points at the mid-point of the trajectory (along great circles on the sphere); then `h += U dt`.
  - `erode(dt)`: erosion, deposition and diffusion with adaptive sub-steps; the budget has `eroded`, `deposited`, `filled` and `volume_change`.
  - `fill_pits`: `"routing"` (default) fills pits only on the surface the rivers see, so mass is conserved; `"surface"` fills lakes instantly and reports the volume as `filled`; `False` does not fill.
- **`LEMCoupler`** samples the velocity just below the surface after every step, moves and erodes the surface every `every` steps, then runs the feedback:
  - `StickyAir`: rock above the surface becomes air, air below it becomes sediment;
  - `ALE`: the top of the mesh goes to the surface, and the nodes below are stretched along z or the radius;
  - `LevelSet(var)`: the surface height onto a mesh variable, for a level-set density such as `(1 - tanh((r - R0 - h) / w)) / 2`.
- **`zero_net_flux=True`** removes the area-mean normal velocity at the SP nodes, reported as `mean_uplift_removed`. A coarse Stokes solution across the sticky-air viscosity jump has a net flux that would lift or sink the whole surface (about 20 % of the peak uplift in Ex2 at test resolution). Both examples use it.
- **Restarts** go through `model.save_state` / `model.load_state` (not for ALE yet).

The old names, and what they are in underworld3:

| `quagmire3.coupling` | `underworld3.coupling.lem` |
|---|---|
| `TectonicSurfaceCoupler(..., feedback="sticky_air", swarm=, material=, air_index=, sediment_index=)` | `LEMCoupler(..., feedback=StickyAir(swarm, material, air_index, sediment_index))` |
| `TectonicSurfaceCoupler(..., feedback="ale", bottom=)` | `LEMCoupler(..., feedback=ALE(bottom))` |
| `coupler.update_surface_field(var)` | `LevelSet(var)` among the feedback strategies |
| `UwspSurface(..., diffusivity=, base_level=)` | `backends.quagmire3.QuagmireModel(..., kappa=)`; the base level comes from the Quagmire |
| `surface.owned` (graph-local indices) | `lem.topology.owned` (a mask of the mesh's vertices) |
| budget `filled_after_move` | counted in `filled` |
| `GoSPLSurface` | `backends.gospl.GosplModel` |
| `BadlandsSurface` | not supported yet |
| `available_surface_models()` | `available_backends()` |

Conventions:

- In a box, `h` is the absolute z of the surface. On a sphere, it is the height above `radius`, and the SP mesh is a sphere of that radius.
- Boundary nodes of a box SP mesh are a fixed base level. Diffusion holds them with Dirichlet conditions; erosion and deposition are masked there.

## Tests (`pytest tests/test_coupling.py`; also under `mpiexec -n 2` / `-n 4`)

| Test | Checks |
|---|---|
| transfer | Exact for linear fields in a box (1e-12); clamps points outside; second-order convergence on the sphere |
| A pass-through | SP off, uniform velocity: the bump moves with < 5 % interpolation error and Δh_SP = 0; the coupler records zero change |
| B steady state | Uniform uplift + diffusion with a fixed base level → the analytic steady state of κ∇²h = −U on the rectangle (within 5 %) |
| C volume balance | ∫Δh_SP dA = deposited − eroded: to 1e-10 with no fill; with surface fill, + the reported filled volume (to 1e-5); to 1e-3 with routing fill (a lake floor that reaches its spill level is capped there), and the lakes stay. ALE mesh volume = volume under the surface |
| D parallel invariance | The same coupled run on 1, 2 and 4 ranks. Box with sticky air: agrees to 1e-8 (solver tolerances). Sphere with ALE: agrees to 1e-12. A flat base with filled lakes agrees to 1e-3 (see below) |
| E ALE | Box and shell: the top on the surface, the bottom fixed, columns ordered, uplift moves the top by U dt |
| net flux | `zero_net_flux` removes a uniform radial uplift exactly; the surface does not move |
| sticky air | Box and shell: no rock above the surface and no air below it after the update |
| F rotation | A bump carried once around the sphere returns; the error and the peak loss shrink with the mesh size |
| G interval convergence | Error against a run coupled every step falls as the interval shrinks (8 → 4 → 2 steps) |
| H external codes | goSPL is underworld3's backend; Badlands is not supported yet; the old names warn |

All 22 coupling tests pass in serial, and 19 on 2 ranks, where pytest skips the three D tests (they start their own MPI runs on 1, 2 and 4 ranks). The other quagmire3 tests still pass (61).

## Changes to quagmire3 that the parallel tests required

- **Flow routing.** `Quagmire._build_down_neighbour_arrays` breaks ties between equal heights with a coordinate key, not the local node order. Flats and filled lakes then route the same way on any number of ranks.
- **Pit filling.** `Quagmire.low_points_swamp_fill` numbers catchments by the coordinates of their pits, not by their global dof index, so filled lakes no longer depend on the partition. `QuagmireModel` uses swamp fill only: `low_points_local_patch_fill` smooths with a k-nearest-node cloud that is cut at partition seams.
- **Diffusion tolerance.** The hillslope solver uses a tight tolerance (1e-10), so results agree across ranks to round-off.

## Known limitations

- **Eulerian SP mesh: interpolation diffusion** (the reviewer's point). Each semi-Lagrangian step re-interpolates the topography. Test F measures the cost: about 25 % of a bump's height lost after one revolution in 24 steps at 0.07 resolution, and about 50 % at 0.14. Second-order departure points remove the drift, but not the diffusion. Mitigations, in order of effort:
    - fewer, longer coupling intervals;
    - a finer SP mesh;
    - higher-order or monotone interpolation;
    - moving SP nodes with occasional remapping (not done yet).
- **Stream-power scheme.** quagmire3's explicit stream-power update uses the nodal slope, so it keeps cutting closed depressions. With the default routing fill, the rivers run over the filled surface and lakes fill only by deposition. A purely fluvial uplift run still does not settle to a clean E = U steady state: lakes without inflowing sediment persist. So test B uses diffusion, and an implicit stream-power solver (Braun & Willett 2013) would be the fix.
- **Flat surfaces.** On flat, filled surfaces, heights that tie to round-off can route differently on different numbers of ranks (agreement 1e-3 rather than round-off).
- **ALE with Stokes.** ALE feedback moves the mesh with `mesh.deform`. A free-surface Stokes run also needs a stabilisation term (FSSA), which these examples do not use; they use sticky air. ALE is covered by the tests with prescribed velocities.
- **Net flux of a coarse Stokes solution.** `zero_net_flux` corrects only the velocity the SP surface receives. The particles still move with the uncorrected flow. In Ex2 at test resolution, the particle surface therefore sinks a little relative to the SP surface each step, and about 900 air particles per step become "sediment". The cure is a finer Stokes mesh (or a free-surface/ALE run).
- **Ex1 and Ex2 at test resolution.** The figures in `output_coupling_ex*` are from short, coarse runs on 2 CPUs: Ex1 at 12×6×8 elements for 6 steps; Ex2 at shell cell 0.15 and SP cell 0.06 for 4 steps. Use the defaults or finer settings for science.
- **Not done yet.** Stratigraphy and marine diffusion are not exchanged (open questions in the plan).
