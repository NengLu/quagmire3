# T1. Meshes and surfaces

Building `Quagmire` surfaces on discs, point clouds, spherical manifolds and shells, and in map projections.
T1.1–T1.3 follow Quagmire's Tutorial Ex2, Ex3 and Ex5; T1.4–T1.7 are new.

Run the notebooks from this folder: they add `../../../src` to `sys.path`. Data paths point to `../../data/`.

| Example | Typical figures |
|---|---|
| **[T1.1](T1.1-Topography-Meshes.ipynb)**<br>A dome with channels on an annulus mesh: slope as a projection and RBF smoothing at three widths. | <img src="figures/T1.1_1.png" width="420"> <img src="figures/T1.1_2.png" width="420"> |
| **[T1.2](T1.2-Surface-Process-Meshes.ipynb)**<br>Upstream integrals and stream power; RBF against streamwise smoothing; outflow analysis of a smooth and a rough surface. | <img src="figures/T1.2_1.png" width="420"> <img src="figures/T1.2_2.png" width="420"> |
| **[T1.3](T1.3-Preprocessing-Surfaces.ipynb)**<br>Pits and lakes: patch fill, swamp fill and the fill depth. | <img src="figures/T1.3_1.png" width="420"> <img src="figures/T1.3_2.png" width="420"> |
| **[T1.4](T1.4-Manifold-Planet.ipynb)**<br>A made-up planet on a `SphericalManifold` and on a `SphericalShell` surface: sea level, rivers, basins, erosion and Laplace–Beltrami creep. Needs `cartopy`, `pyvista`. | <img src="figures/T1.4_1.png" width="420"> <img src="figures/T1.4_2.png" width="420"> |
| **[T1.5](T1.5-Earth-SphericalManifold.ipynb)**<br>The Earth (ETOPO1 from `data/`) on `SphericalManifold`: rivers, land pits, the ten largest basins, landscape evolution. | <img src="figures/T1.5_1.png" width="420"> <img src="figures/T1.5_2.png" width="420"> |
| **[T1.6](T1.6-Earth-SphericalShell.ipynb)**<br>The same Earth workflow on the outer surface of a `SphericalShell`; surface fields written onto the shell. | <img src="figures/T1.6_1.png" width="420"> <img src="figures/T1.6_2.png" width="420"> |
| **[T1.7](T1.7-Map-Projections.ipynb)**<br>A volcano given in longitude–latitude (EPSG:4326), routed on a mesh in degrees and on one in GDA2020 / MGA 56: the degree mesh turns steepest descent by up to 11.6°. Needs `pyproj`. | <img src="figures/T1.7_1.png" width="420"> |
