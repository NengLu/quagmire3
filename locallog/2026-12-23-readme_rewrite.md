# README rewritten: short and clear; details moved (2026-12-23)

`README.md` went from 663 lines to 145. It now has:

- what quagmire3 is;
- installation (the options table and the requirements);
- a quick start;
- the package (one table, what is beyond Quagmire, the changed defaults);
- the examples, as a simple list of folders;
- the documentation list;
- the tests;
- the layout.

Nothing was deleted; the rest moved, unchanged apart from paths:

| Moved to | Sections |
|---|---|
| `examples/README.md`, under "Details" | Tutorials (the notebook table, differences from Quagmire), Worked examples (the quagmire3 additions they rely on), WIP, Coupling, Geomorphic analysis, Benchmarks: what they cover, Defaults changed by the benchmarks |
| `docs/User_guide.md` (new) | Installation details, Design, Other surface-process backends, Depressions/flats/embankments/lagoons, Physical units, Map projections, Quagmire → quagmire3 (the API table), How it works, Manifold meshes, Verification, Findings in the original Quagmire, Notes, Repository layout |

Links in the moved text were fixed for the new places (tutorial notebooks under `T*_*/`, docs-relative
paths). All relative links and the guide's contents anchors resolve.
