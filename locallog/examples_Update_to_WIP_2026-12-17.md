# examples/Update renamed examples/WIP (2026-12-17)

The folder of precipitation-driven erosion examples (`Ex8P-ErosionDepositionPrecipitation` and the three
`Australia-Monsoon-Landscapes*` notebooks) is now `examples/WIP/`, for work in progress.

- **Moved.** Its five files were copied, unchanged, to `examples/WIP/`. The notebooks use paths relative to
  their folder (`../../src`, `../../data/`, their own `figures_*` folders), which are the same at the new place.
- **Updated:**
  - `examples/WIP/README.md`: the title;
  - `README.md`: the tree entry, the section heading (now "WIP: precipitation-driven erosion and the
    Australian monsoon"), the paths, and the pointer in the quick start;
  - `docs/quagmire3_summary.md`: the table of examples and the monsoon-study path.

  `locallog/` keeps the old name, as history.
- **Leftover.** The files in `examples/Update/` are now one-line "moved" notes. I can't delete files from this
  session, so delete the folder:

  ```bash
  rm -rf "$HOME/env/Claude outputs/coupling/uwspcm/examples/Update"
  ```
