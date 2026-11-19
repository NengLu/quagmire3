# Coupling uw3 tectonics with surface processes (`uwsp.coupling`)

Step 1 of the implementation plan in `Coupling_uw3_tectonics_surface_processes.md`:

- the coupler;
- the uwsp adapter;
- a separate, finer surface-process (SP) mesh;
- cached parallel transfers;
- sticky-air and ALE feedback;
- box and sphere.

goSPL and Badlands have adapters that only check the import for now (steps 4 and 5).

| File | What it shows |
|---|---|
| `Ex1-Box-StickyAir-Coupling.py` / `.ipynb` | 3-D box. Stokes with a crust under sticky air and a buoyant body at depth, coupled every step with uwsp: stream-power erosion, Yuan et al. deposition and hillslope diffusion on a 2-D mesh about 3× finer. Figures go to `output_coupling_ex1/`. |
| `Ex2-Sphere-StickyAir-Coupling.py` / `.ipynb` | The same on a planet: a spherical shell with sticky air, and uwsp on a `SphericalManifold` with sea level as the base level. The buoyancy of rock and air comes from the SP surface written onto the Stokes mesh (`coupler.update_surface_field`, a level set), because sparse particles in a thin sticky-air layer drive spurious convection at this resolution. Particles still record rock, air and sediment. Figures go to `output_coupling_ex2/`. |
| `../../tests/test_coupling.py` | Tests A–H of the plan (below). |

Run the examples with `mpiexec -n 4 python Ex1-Box-StickyAir-Coupling.py`. Optional environment variables:

- `EX_RES=16,8,10`: Stokes elements in the box;
- `EX_SHELL_CELL=0.12`, `EX_SP_CELL=0.05`: mesh sizes in the shell;
- `EX_STEPS`: number of steps.

## The pieces

```python
from uwsp.coupling import UwspSurface, TectonicSurfaceCoupler, available_surface_models

surface = UwspSurface(sp, erosion, diffusivity=kappa, geometry="box")   # or "sphere", radius=R0
coupler = TectonicSurfaceCoupler(mesh, v, surface, feedback="sticky_air",  # or "ale"
                                 every=1, swarm=swarm, material=material,
                                 air_index=AIR, sediment_index=SEDIMENT)
for step in range(n_steps):
    stokes.solve()
    swarm.advection(v.sym, dt)
    coupler.step(dt)          # collective: call it on every rank after every Stokes step
```

- **`SurfaceInterpolator`** (`transfer.py`) is the S → T transfer and the interpolation of the semi-Lagrangian step.
  - Each query point is sent to the ranks whose surface cells may contain it. The best cell wins, ties going to the lowest rank, and the vertices and weights are kept.
  - Each later `apply` is one exchange.
  - The result is the P1 interpolant, which does not depend on the partition.
  - Points outside the surface are clamped to its nearest point.
  - In a box the transfer uses (x, y); on a sphere it uses the direction, so a query point may be at any radius.
- **`UwspSurface`** (`adapters.py`) wraps `uwsp.Quagmire` and its erosion model. Each coupling interval it does two things:
  - `move(v_h, U, dt)`: semi-Lagrangian advection, with departure points taken at the mid-point of the trajectory (along great circles on the sphere); then `h += U dt`.
  - `erode(dt)`: erosion, deposition and diffusion with adaptive sub-steps. It returns Δh_SP and a budget (`eroded`, `deposited`, `filled`, `filled_after_move`, `volume_change`).
  - `fill_pits` decides how closed depressions are treated:
    - `"routing"` (default): pits are filled only on the surface the rivers see. Lakes fill by deposition and never above their spill level, and mass is conserved (`volume_change = deposited − eroded`).
    - `"surface"`: lakes are filled instantly, and the volume added is reported as `filled` and `filled_after_move`.
    - `False`: no filling.
- **`TectonicSurfaceCoupler`** (`coupler.py`) runs the coupling interval.
  - After every step it samples the velocity at the SP nodes, just below the surface.
  - Sticky air: it averages the displacement over `every` steps, then moves and erodes the SP surface. Rock above the surface becomes air, and air below it becomes sediment.
  - ALE: the surface follows the flow every step, and the processes run every `every` steps. The top of the mesh is set to the SP surface and the nodes below are stretched along z (box) or the radius (sphere). Horizontal and angular positions never change, so the T-node interpolator is built once.
- **`zero_net_flux=True`** (coupler option) removes the area-mean normal velocity at the SP nodes, and reports it as `mean_uplift_removed`.
  - A material surface over a closed, incompressible interior has no net flux.
  - A coarse Stokes solution with a large viscosity jump (sticky air) can have one, which would lift or sink the whole surface.
  - In Ex2 at test resolution it was about 20 % of the peak uplift. Both examples use the option.
- **`coupler.update_surface_field(var)`** writes the SP height onto a P1 variable of the tectonic mesh, for a level-set density such as `(1 - tanh((r - R0 - h) / w)) / 2`.
- **`GoSPLSurface`, `BadlandsSurface`**: only import checks for now.
  - `available_surface_models()` reports what is installed.
  - Creating an adapter raises `ImportError` when the package is missing.
  - Their methods raise `NotImplementedError`, with what step 4 or 5 will add.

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
| H external codes | goSPL / Badlands: import checks only |

All 21 coupling tests pass in serial and on 2 and 4 ranks. On 2 and 4 ranks pytest skips the three D tests, which start their own MPI runs on 1, 2 and 4 ranks. The earlier uwsp tests still pass (23).

## Changes to uwsp that the parallel tests required

- **Flow routing.** `Quagmire._build_down_neighbour_arrays` breaks ties between equal heights with a coordinate key, not the local node order. Flats and filled lakes then route the same way on any number of ranks.
- **Pit filling.** `Quagmire.low_points_swamp_fill` numbers catchments by the coordinates of their pits, not by their global dof index, so filled lakes no longer depend on the partition. `UwspSurface` uses swamp fill only: `low_points_local_patch_fill` smooths with a k-nearest-node cloud that is cut at partition seams.
- **Diffusion tolerance.** The hillslope solver uses a tight tolerance (1e-10), so results agree across ranks to round-off.

## Known limitations

- **Eulerian SP mesh: interpolation diffusion** (the reviewer's point). Each semi-Lagrangian step re-interpolates the topography. Test F measures the cost: about 25 % of a bump's height lost after one revolution in 24 steps at 0.07 resolution, and about 50 % at 0.14. Second-order departure points remove the drift, but not the diffusion. Mitigations, in order of effort:
    - fewer, longer coupling intervals;
    - a finer SP mesh;
    - higher-order or monotone interpolation;
    - moving SP nodes with occasional remapping (not done yet).
- **Stream-power scheme.** uwsp's explicit stream-power update uses the nodal slope, so it keeps cutting closed depressions. With the default routing fill, the rivers run over the filled surface and lakes fill only by deposition. A purely fluvial uplift run still does not settle to a clean E = U steady state: lakes without inflowing sediment persist. So test B uses diffusion, and an implicit stream-power solver (Braun & Willett 2013) would be the fix.
- **Flat surfaces.** On flat, filled surfaces, heights that tie to round-off can route differently on different numbers of ranks (agreement 1e-3 rather than round-off).
- **ALE with Stokes.** ALE feedback moves the mesh with `mesh.deform`. A free-surface Stokes run also needs a stabilisation term (FSSA), which these examples do not use; they use sticky air. ALE is covered by the tests with prescribed velocities.
- **Net flux of a coarse Stokes solution.** `zero_net_flux` corrects only the velocity the SP surface receives. The particles still move with the uncorrected flow. In Ex2 at test resolution, the particle surface therefore sinks a little relative to the SP surface each step, and about 900 air particles per step become "sediment". The cure is a finer Stokes mesh (or a free-surface/ALE run).
- **Ex1 and Ex2 at test resolution.** The figures in `output_coupling_ex*` are from short, coarse runs on 2 CPUs: Ex1 at 12×6×8 elements for 6 steps; Ex2 at shell cell 0.15 and SP cell 0.06 for 4 steps. Use the defaults or finer settings for science.
- **Not done yet.** Stratigraphy and marine diffusion are not exchanged (open questions in the plan).
