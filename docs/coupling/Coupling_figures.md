# Coupling figures: a tectonic model (TM) and a landscape evolution model (LEM)

Made 2026-12-18 from `uw3coupling/coupling/surface/` (coupler.py, transfer.py, protocol.py, placement.py, bridge.py, backends/) and `quagmire3/src/quagmire3/coupling/`.

Names used here:
- **TM**: the underworld3 tectonic model.
- **LEM**: the landscape evolution model, `SurfaceModel` in the code; quagmire3 is its `"uwsp"` backend.
- **Coupler-TMnLEM**: `SurfaceCoupler` in the code.

The geometry is a sketch (box, synthetic topography, hand-made partitions), not a uw3 run. Fig 4's routing re-implements `SurfaceInterpolator`'s rules (box test, min-barycentric score, ties to the lower rank) on those meshes; real partitions come from PETSc/ParMETIS.
Scripts: `scripts/` (matplotlib + scipy; run `python3 fig1_architecture.py` etc. from there; figures are written to this folder).

## 1. Architecture

Coupler-TMnLEM between the TM and the LEM; feedback strategies (StickyAir, LevelSet, ALE; FreeSurface not yet); backend placements (distributed: uwsp/quagmire3, goSPL; root: fastscape, landlab; remote: bridge).

![Architecture](fig1_coupling_architecture.png)

## 2. One coupling interval

Default `every = 1`: one TM step, then the LEM moves and erodes over that same dt, dividing it into adaptive sub-steps (each at most half its stability estimate, `estimate_dt`). The LEM sub-steps, not the TM. `every = N` (optional) averages the velocity over N TM steps before one LEM step, worth it only when the TM dt is far below the LEM time scale. ALE moves the LEM surface and the TM mesh after every TM step (`follows_flow`). Below: a computed 1-D sketch of `move` (semi-Lagrangian + uplift) then `erode`, and the Δh_SP that is reported.

![Coupling interval](fig2_coupling_interval.png)

## 3. Different resolutions

Fine LEM mesh (spacing 0.04) on a coarse TM mesh (0.25): LEM → TM by P1 barycentric weights, TM → LEM velocity sampled below min(h, top); the relief a coarse ALE top cannot carry; the three feedbacks on one section.

![Resolutions](fig3_coupling_resolutions.png)

## 4. Parallel

Independent partitions of the TM and LEM meshes over the same 3 ranks; overlap cells and bounding boxes; which rank answers each query; communication matrices (distributed, root placement, TM → LEM); the SurfaceInterpolator protocol (allgather boxes → alltoall locate → best-score vote → cache → apply = one alltoall).

![Parallel](fig4_coupling_parallel.png)
