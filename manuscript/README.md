# Manuscript

Elsevier `elsarticle` preprint of the CS-LOO-RVFL paper.

* `main.tex`, `sections/*.tex`, `refs.bib`: text and references (author fields are placeholders).
* `highlights.tex`: highlights for the submission system.
* `data/`: merged results of the GitHub Actions runs 47634495712 (main study, label noise, heart-failure
  application, pre-registered gate, LOO study; summary in `data/PAPER_RESULTS.md`) and 47664130579 (TYLCV case
  study, corrected labels), copied from the run artifacts.
* `make_tables.py` -> `tables/*.tex` and `tables/keyfacts.json`; `make_figures.py` -> `figures/fig_noise.pdf`,
  `fig_ir.pdf`, `fig_time.pdf`, `fig_loo_study.pdf`, `fig_case_study.pdf`. `fig_cd_gmean.png`, `fig_wtl.pdf` and
  `fig_ablation.pdf` come from the run artifacts (`make_paper_figures.py`).
* The `paper` workflow regenerates tables and figures, compiles `main.pdf` and `highlights.pdf`, and commits them.
