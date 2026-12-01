# LaTeX source of the ECC–RWG article (IEEE TAES template)

- `main.tex` — entry point (compile with pdfLaTeX + BibTeX; on Overleaf set Compiler = pdfLaTeX, Main document = main.tex).
- `macros.tex` — single source of notation; `\todo{}` marks author information still to be entered (names, funding).
- `SYMBOLS.md` — symbol self-check table (one symbol, one meaning); not part of the paper.
- `sections/` — one file per section: abstract, Section I (introduction), Sections II–IV (methods), Section V
  (simulations with the round-3 formal results, `docs/paper/facts/08`), Section VI (conclusion), Appendix A (proofs)
  and Appendix B (time-to-go of the potential and additional parameters).
- `figures/fig_*.pdf` — compiled figures included by the paper (Overleaf needs only these PDFs).
  Fig. 1 `fig_scene`; Fig. 2 `fig_timeline`; Fig. 3 `fig_framework`; Fig. 4 `fig_rwg_{a,b}`;
  Fig. 5 `fig_coord` (Figs. 4 and 5 share one float); Fig. 6 `fig_res_learn`; Fig. 7 `fig_res_caseA_{traj,err}` (task A trajectory and errors);
  Fig. 8 `fig_res_caseA_{con,wr}` (task A constraints and wrench); Fig. 9 `fig_res_caseB` (task B);
  Fig. 10 `fig_res_outcome` (outcomes, time, Δv); Fig. 11 `fig_res_cond` (task conditions).
- `figures/src/make_r3_data.py` — converts `evidence/R3_FORMAL/` (training curves, outcomes, paired comparisons,
  strata, spin curve, 2-s case rows and 0.1-s traces) into `figures/src/data/` and prints the numbers used in
  Section V and Table IV; run it before `build.sh` when the evidence changes.
- `figures/src/` — TikZ/pgfplots sources of the figures and `build.sh` (run `sh figures/src/build.sh` to rebuild all
  PDFs; `gen_scene.py` generates the 3-D projection of Fig. 1). Edit sources, then rebuild; never edit the PDFs.
- `refs.bib` — references (checked against the PDFs in References/ and the publisher records).
- `IEEEtaes.cls`, `IEEEtaes.bst` — official TAES template files (unchanged).

Facts come from `docs/paper/facts/`; writing sources and the structural template are in `References/REFERENCE_ANALYSIS.md`.
Terminology: "execution-opportunity coordination", "last window", "direct entry", "realizable grid intent", "coordination map",
"intervention feedback" (cost c_I), "coordinated kernel".
