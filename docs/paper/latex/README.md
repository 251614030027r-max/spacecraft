# LaTeX source of the ECC–RWG article (IEEE TAES template)

- `main.tex` — entry point (compile with pdfLaTeX + BibTeX; on Overleaf set Compiler = pdfLaTeX, Main document = main.tex).
- `macros.tex` — single source of notation; `\todo{}` marks author information still to be entered (names, funding).
- `SYMBOLS.md` — symbol self-check table (one symbol, one meaning); not part of the paper.
- `sections/` — one file per section: abstract, Section I (introduction), Sections II–IV (methods), Section V
  (simulations with the round-3 formal results, `docs/paper/facts/08`), Section VI (conclusion), Appendix A (proofs)
  and Appendix B (time-to-go of the potential and additional parameters).
- `figures/fig_*.pdf` — compiled figures included by the paper (Overleaf needs only these PDFs).
  Fig. 1 `fig_scene`; Fig. 2 `fig_timeline`; Fig. 3 `fig_framework`; Fig. 4 `fig_rwg_{a,b}`; Fig. 5 `fig_coord`;
  Fig. 6 `fig_res_learn` (training: capture rate, replacements); Fig. 7 `fig_res_caseA` (task A trajectory and errors);
  Fig. 8 `fig_res_caseA_con` (task A constraints and wrench); Fig. 9 `fig_res_mech` (intents and coordination);
  Fig. 10 `fig_res_caseB` (task B); Fig. 11 `fig_res_outcome` (outcomes, cumulative captures, Δv); Fig. 12 `fig_res_cond`.
- `figures/src/` — TikZ/pgfplots sources of Figs. 1–5 and `build.sh` (run `sh figures/src/build.sh` to rebuild them;
  `gen_scene.py` generates the 3-D projection of Fig. 1) and `make_r3_figs.py`, which draws Figs. 6–12 with matplotlib
  directly from `evidence/R3_FORMAL/` (`python docs/paper/latex/figures/src/make_r3_figs.py` from the repository root;
  shared palettes: methods, execution modes, outcomes). Edit sources, then rebuild; never edit the PDFs.
- `refs.bib` — references (checked against the PDFs in References/ and the publisher records).
- `IEEEtaes.cls`, `IEEEtaes.bst` — official TAES template files (unchanged).

Facts come from `docs/paper/facts/`; writing sources and the structural template are in `References/REFERENCE_ANALYSIS.md`.
Terminology: "execution-opportunity coordination", "last window", "direct entry", "realizable grid intent", "coordination map",
"execution command", "same execution architecture", "capture rate", "intervention feedback" (cost c_I), "coordinated kernel".
