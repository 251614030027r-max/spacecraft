# ECC–RWG manuscript — IEEE TAES

This submission candidate uses the final frozen simulation evidence and preserves the established problem formulation, mathematical derivations, and article structure. Author names, affiliations, correspondence, funding and publication metadata remain to be completed by the authors in `main.tex`. Confirm the AI-use acknowledgment against the authors' actual use before submission.

## Compile

Open `main.tex` in Overleaf (pdfLaTeX and BibTeX). The current vector figures, bibliography, TAES class and style are included. Locally, `sh build_paper.sh` compiles the paper. The TAES class and bibliography style are unchanged from the prior editorial manuscript.

## Reproduce the figures and audit the data

- `sh figures/src/build.sh` regenerates the five standalone geometric/method figures.
- `python3 figures/src/verify_data.py` checks the bundled display-data checksums, packet decoding, event times, condition sizes and manuscript anchors.
- `python3 figures/src/make_figures.py` regenerates all seven simulation figures from `figures/data/final/`. Requires NumPy, pandas, and Matplotlib; the plotted serif font is Liberation Serif.
- `python3 figures/src/unpack_plot_data.py` decodes the bundled numeric packets into their CSV tables. No network access or new simulation is needed to reproduce the figures.
- `python3 figures/src/extract_plot_data.py /path/to/evidence/R4_FINAL` provides a raw-evidence audit against the specified Git blobs and packaged display tables (requires a checkout of the private scientific repository). Source locations and Git blob IDs are in `figures/data/final/SOURCE_MANIFEST.json`.

The full raw data remain in the scientific repository. This package contains their directly extracted plotting tables, selected exact summary values and a reproducible plotting implementation, rather than duplicating the entire experiment archive. See `REPRODUCTION.md` for the extraction conventions. The packaged checks and PDF rebuild were run locally; the optional checkout-based audit is provided for the authors and was not run end-to-end here because the local rendering environment cannot clone the private repository. All raw task records were accessed and counted through the connected GitHub interface. Official bootstrap intervals are preserved from the frozen readout.

## Figure numbering

1. Scenario; 2. Nominal window timing; 3. ECC framework; 4. RWG geometry and analytic alignment (two vector files); 5. Learning process; 6. Task A/B trajectories; 7. Task A closed-loop responses; 8. Opportunity prediction and actual grid replacement; 9. Task B mode and encounter history; 10. Nominal comparative performance; 11. Performance across task conditions.

`SYMBOLS.md` is the symbol reference. `V8_to_V9.diff` records manuscript-source changes. `V9_changes.md` summarizes the editorial and scientific-data updates.
