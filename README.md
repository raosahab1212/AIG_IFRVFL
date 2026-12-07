# CS-LOO-RVFL: Self-Tuning Cost-Sensitive RVFL Networks for Class-Imbalance Learning

This repository contains the code and the experimental results of the paper

> P. Yadav and A. K. Tiwari, "Exact leave-one-out self-tuning of cost-sensitive random vector functional link networks
> for imbalanced classification," manuscript, 2026.

If you use this code, please cite the paper (the citation will be updated after publication).

## Description

**CS-LOO-RVFL** handles class imbalance without generating or discarding samples (no over- or under-sampling):

1. **Cost-sensitive RVFL.** Each sample is weighted by its class rarity `R_c^alpha` with `R_c = N_max / N_c`; the
   output layer is the closed-form weighted ridge solution `Beta = (I + lam H^T W H)^{-1} lam H^T W T`, with direct
   links and an output intercept.
2. **Exact closed-form leave-one-out self-tuning.** For a fixed hidden layer, the leave-one-out outputs of the
   weighted ridge fit follow from the hat-matrix diagonal without refitting.  The ridge constant `lam`, the
   class-cost exponent `alpha in {0.5, 1, 2}` and the decision threshold on the minority score are chosen inside
   the model by the exact LOO G-mean, i.e. an N-fold validation for the price of one factorisation per setting.
   It matches k-fold selection in G-mean at a fraction of its cost and improves the threshold-free metrics.
3. **Seed ensemble.** Five such self-tuned networks with different random hidden layers are averaged.

The mathematical results (exact weighted LOO, the eigen-path for the whole lam path, the population target of the class cost, exact threshold, and why LOO selection beats k-fold selection with few minority samples) are stated and proved in [`THEORY.md`](THEORY.md).

Only the hidden-layer width is left to the outer protocol.  `make_cs_loo_rvfl()` builds the model;
`test_aig_ifrvfl.py` checks that the closed-form LOO outputs equal brute-force refits.

### Earlier model (now a baseline and an ablation)

The earlier model, **AIG-IFRVFL (GIF)**, combines granular balls, a fuzzy layer and an RVFL network:

1. **Granular balls.** The training set is split into balls by 2-means with a rarity-calibrated (prevalence-balanced)
   purity rule and an adaptive purity threshold, so minority regions are covered by finer balls.
2. **Granular fuzzy layer.** A class-weighted RVFL is fitted once; every sample receives the trust
   `s_i = sigmoid(m_i / t)` from its exact closed-form leave-one-out margin `m_i`. The rarity-calibrated membership
   of each ball is computed from these trusted counts, and the ball triple is a q-rung orthopair fuzzy set:
   `mu^q + nu^q + pi^q = 1`, `nu^q = (1 - mu^q)(1 - b_j)`, `pi^q = (1 - mu^q) b_j`, with the geometric ambiguity `b_j`
   of the ball as hesitation (`q = 1` intuitionistic, the default; `q = 2` Pythagorean; `q = 3` Fermatean).
   The trust is refined over three rounds.
3. **Weighted RVFL.** The network is fitted on all samples with weights `omega_i = R_{y_i} (1 - nu_{j(i), y_i}^q)^(1/q)`
   (class rarity times trust), using the closed-form weighted ridge solution of the output layer.

Options for the ablations: label refurbishment, entropy-based hesitation, Szmidt-Kacprzyk entropy damping,
per-sample instead of ball-level trust, and the earlier reliability / consistency weighting (`AIG-IFRVFL (tuned)`).

The repository also contains re-implementations of three published competitors (`competitors.py`):

* **GB-RVFL**: M. Sajid, A. Quadir, M. Tanveer, Pattern Recognition, 2025 (doi:10.1016/j.patcog.2024.111142).
* **GE-IFRVFL-CIL**: M. A. Ganaie, M. Sajid, A. K. Malik, M. Tanveer, IEEE TNNLS, 2024 (doi:10.1109/TNNLS.2024.3353531).
* **IF-RVFL**: the intuitionistic-fuzzy RVFL, i.e., GE-IFRVFL-CIL without graph embedding and class weights.

## Demo

```python
from aig_ifrvfl import make_cs_loo_rvfl

model = make_cs_loo_rvfl(n_ensemble=5, hidden_units=100, random_state=0)   # proposed CS-LOO-RVFL
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

from aig_ifrvfl import make_variant
model = make_variant("AIG-IFRVFL (GIF)", random_state=0)                   # earlier granular-ball model
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
scores = model.decision_function(X_test)
```

`AIGIFRVFL` is a scikit-learn estimator, so `clone`, `Pipeline` and `GridSearchCV` work. Defaults of the
`AIG-IFRVFL (GIF)` variant: 100 hidden nodes, tanh activation, `lam = 0.1`, minimum ball size `n_min = 10`,
adaptive purity threshold `tau0 = 0.6`, `kappa = 0.3`, `tau in [0.55, 0.95]`, trust temperature `t = 0.25`,
`q_rung = 1`, three trust rounds, output-layer intercept, argmax decision. In the experiments `lam`, the number of
hidden nodes, `n_max` and the temperature are tuned inside the training folds (see `run_experiments.py`).

## Reproducing the experiments

**On GitHub Actions (recommended).** Actions tab -> `experiments` -> Run workflow. `mode = paper` runs the gated
study: stage 1 runs the unit tests, the first repetition of the 5 x stratified 10-fold main study and the LOO study,
and evaluates the pre-registered criteria (`novelty_gate.py`); stage 2 (only if the gate passes, or with `force`)
runs the other four repetitions, the label-noise study, the heart-failure application and the TYLCV case study,
and merges everything. `quick` is a smoke test on 4 datasets. `datasets = all` uses the 34 core KEEL datasets plus
15 larger / harder KEEL and UCI ones (`core` = the 34 only); `gate_run_id` reuses stage 1 of an earlier run;
`studies = case-study` runs only the case study. The run's `results` artifact contains every merged result and
`PAPER_RESULTS.md` (tables and statistical tests). The `paper` workflow rebuilds the tables, figures and PDF of
the manuscript from `manuscript/data/`.

**On one machine.**

```
pip install -r requirements-lock.txt     # exact versions used for the results
python download_keel.py                  # 34 KEEL datasets and the heart-failure data -> data/
python download_extra.py                 # 15 larger / harder KEEL and UCI imbalanced datasets -> data/
python test_aig_ifrvfl.py                # unit tests
python run_experiments.py --mode cv10x5 --models "CS-LOO-RVFL,CS-LOO - ensemble,..." --out results/all_main
python run_noise.py --models "CS-LOO-RVFL,..." --noise 0,0.05,0.1,0.2 --schemes random,minority --out results/all_noise
python run_loo_study.py                  # LOO selection vs k-fold CV vs oracle; ensemble size -> results/loo_study/
python run_application.py --candidate --balanced --out results/application_proposed
python run_case_study.py --models "CS-LOO-RVFL,..."   # TYLCV case study -> results/case_study/
python analyze_results.py results        # -> results/PAPER_RESULTS.md
```

The model lists of the paper are `MAIN_MODELS` and `NOISE_MODELS` in `.github/workflows/experiments.yml`.
`run_experiments.py` and `run_noise.py` accept `--mode quick` for a short smoke test and `--only <datasets>` for a
subset. Runs are check-pointed per dataset and resume when restarted.

Protocol: stratified 10-fold cross-validation with min-max normalised features; inside every training fold, each
model is tuned by a stratified 3-fold random search with 20 configurations, selected by G-mean. Imputation,
normalisation, class weights, ball construction and SMOTE are fitted on the training folds only; CS-LOO-RVFL searches only its hidden-layer width this way and selects lam, alpha and the threshold internally by exact LOO on the training fold. Metrics: accuracy,
AUC = (1 + TPR - FPR) / 2, F-measure, G-mean1 = sqrt(TPR * TNR) and G-mean2 = sqrt(precision * recall), with the
minority class as the positive class; the threshold-free minority ROC-AUC and PR-AUC are also recorded.

Compared models: RVFL, class-weighted RVFL, GB-RVFL, IF-RVFL, GE-IFRVFL-CIL and the earlier AIG-IFRVFL (RVFL
family); logistic regression, RBF SVM, random forest, extra trees, AdaBoost, XGBoost, LightGBM and CatBoost, each
without and with class-balanced weights; imbalance-specific learners (`--imbalance`): Balanced RF, EasyEnsemble and
RUSBoost (under-sampling ensembles) and SMOTE-SVM / SMOTE-LightGBM (over-sampling reference; the proposed model
itself never over-samples). Matched controls give the class-weighted RVFL the same intercept, leave-one-out
threshold, seed ensemble and leave-one-out model selection as the proposed model.

Note on metrics: the column `auc` is the single-threshold AUC (1 + TPR - FPR) / 2, which equals the balanced accuracy
of the decision; reports label it **BAcc**. The threshold-free ranking metric is `roc_auc_minority` (**ROC-AUC**).

## Results

`manuscript/data/` holds the merged results of the GitHub Actions runs used in the paper: raw per-fold results
(`main_results.csv.gz`, `loo_study.csv`), summary tables, statistical tests (Friedman, Iman-Davenport, Nemenyi,
Wilcoxon-Holm, win/tie/loss), the gate decision and a `REPORT.md` per study; `PAPER_RESULTS.md` summarises the full
study.

## Files

| File | Description |
|---|---|
| `aig_ifrvfl.py` | Models: CS-LOO-RVFL (exact-LOO self-tuning, seed ensemble) and the earlier granular-ball AIG-IFRVFL |
| `competitors.py` | Re-implementations of GB-RVFL, IF-RVFL and GE-IFRVFL-CIL |
| `experiment_utils.py` | KEEL loader, metrics, Friedman / Nemenyi / Wilcoxon-Holm tests |
| `run_experiments.py` | Main cross-validation comparison and ablations |
| `run_noise.py` | Label-noise robustness study (random and minority-only flips) |
| `run_loo_study.py` | LOO selection vs k-fold CV vs oracle, selection cost, ensemble size |
| `run_application.py` | Cardiovascular application (heart-failure mortality) |
| `run_case_study.py` | Real-world case study: TYLCV virulence (DeepTYLCV data, `data_case_study/`), 5 x 10-fold CV and independent test set, same protocol |
| `run_realworld.py` | Oil spill application (OpenML `oil_spill`, IR 21.9), same protocol; workflow `realworld.yml` |
| `novelty_gate.py` | Pre-registered evaluation gate (criteria C1, C2, C3, M) |
| `merge_results.py` | Merges the per-dataset results of a split (GitHub Actions) run |
| `analyze_results.py` | Paper tables and statistical tests from a merged run (`PAPER_RESULTS.md`) |
| `make_paper_figures.py`, `make_figures.py` | Figures of a merged run |
| `download_keel.py` | Downloads the 34 KEEL datasets and the heart-failure dataset |
| `download_extra.py` | Downloads the 15 additional KEEL and UCI imbalanced datasets |
| `test_aig_ifrvfl.py` | Unit tests (including exact LOO and eigen-path against brute-force refits) |
| `THEORY.md` | Propositions and proofs |
| `data_case_study/` | TYLCV descriptors and sequences of the case study |
| `manuscript/` | Elsevier manuscript, its tables and figures, and the results it is built from (`manuscript/data/`) |
| `.github/workflows/` | `experiments.yml` (gated experiments), `realworld.yml` (oil spill application), `tests.yml` (unit tests), `paper.yml` (builds the manuscript PDF) |

## Remarks

The datasets are not redistributed here; `download_keel.py` fetches them from the KEEL and UCI repositories. Please
report bugs to the contacts below.

## Contact

Pratik Yadav (pratikyadav269@gmail.com) and Dr. Anoop Kumar Tiwari (dranoop@cuh.ac.in), Central University of
Haryana, India.
