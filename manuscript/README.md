# Manuscript

Elsevier `elsarticle` preprint of the CS-LOO-RVFL paper.

* `main.tex`, `sections/*.tex`, `refs.bib`: text and references (author fields are placeholders).
* `highlights.tex`: highlights for the submission system.
* `data/`: merged results of the GitHub Actions runs 47634495712 (main study, label noise, heart-failure
  application, pre-registered gate, LOO study) and 47664130579 (TYLCV case study, corrected labels), copied from
  the `paper-assets` branch.
* `make_tables.py` -> `tables/*.tex` and `tables/keyfacts.json`; `make_figures.py` -> `figures/fig_noise.pdf`,
  `figures/fig_ir.pdf`. The other figures come from the run artifacts.
* The `paper` workflow regenerates tables and figures, compiles `main.pdf` and `highlights.pdf`, and commits them.
