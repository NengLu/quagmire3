# 1. Tutorials

The quagmire3 API, in the order to learn it. Each subfolder has a README with one or two typical figures per
notebook, and a `figures/` folder.

| Folder | Notebooks | Topic |
|---|---|---|
| [T1_Meshes](T1_Meshes/README.md) | T1.1–T1.7 | surfaces on discs, point clouds, spheres and in map projections |
| [T2_Flow](T2_Flow/README.md) | T2.1–T2.3 | receivers, catchments, depressions, lagoons and embankments |
| [T3_SurfaceProcesses](T3_SurfaceProcesses/README.md) | T3.1–T3.6 | hillslope diffusion, erosion–deposition, landscape evolution, physical units |
| [T4_Coupling](T4_Coupling/README.md) | T4.1–T4.2 | underworld3 Stokes coupled with quagmire3 (needs the underworld3 coupling branch) |
| [T5_Analysis](T5_Analysis/README.md) | T5.1–T5.5 | model output: profiles, χ, ksn, basins, sediment budgets |

**Names.** The tutorials used to follow Quagmire's numbering. The old names are:

| Now | Was | Now | Was |
|---|---|---|---|
| T1.1 | Tutorial/Ex2 | T2.3 | Tutorial/Ex13 |
| T1.2 | Tutorial/Ex3 | T3.1 | Tutorial/Ex7a |
| T1.3 | Tutorial/Ex5 | T3.2 | Tutorial/Ex7b |
| T1.4 | Tutorial/Ex10 | T3.3 | Tutorial/Ex8a |
| T1.5 | Tutorial/Ex11 | T3.4 | Tutorial/Ex8b |
| T1.6 | Tutorial/Ex12 | T3.5 | Tutorial/Ex9 |
| T1.7 | Tutorial/Ex15 | T3.6 | Tutorial/Ex14 |
| T2.1 | Tutorial/Ex4 | T4.1, T4.2 | Coupling/Ex1, Ex2 |
| T2.2 | Tutorial/Ex6 | T5.1–T5.5 | Tutorial_analysistools/A0–A4 |

Run each notebook from its own folder: it adds `../../../src` to `sys.path`.
