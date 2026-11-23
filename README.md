# AIG-IFRVFL: Granular-Ball Intuitionistic-Fuzzy Weighting for Imbalanced RVFL Networks

This repository contains the code and the complete experimental results of the paper

> P. Yadav and A. K. Tiwari, "Granular-Ball Intuitionistic-Fuzzy Weighting for Imbalanced Random Vector Functional
> Link Networks: Formulation, Analysis and Evaluation," manuscript, 2026.

If you use this code, please cite the paper (the citation will be updated after publication).

## Description

AIG-IFRVFL splits the training set into granular balls with a prevalence-balanced (rarity-calibrated) purity rule.
Each ball yields an intuitionistic-fuzzy membership, non-membership and hesitation from its balanced class
composition and geometric ambiguity, and a scale-free reliability. The RVFL network is fitted on all samples with
weights `omega_i = R_{y_i}^alpha * Q_{j(i)}^beta * mu_{j(i),y_i}^gamma` (class rarity, ball reliability, label
consistency), using the closed-form weighted ridge solution of the output layer.

The repository also contains re-implementations of three published competitors (`competitors.py`):

* **GB-RVFL**: M. Sajid, A. Quadir, M. Tanveer, Pattern Recognition, 2025 (arXiv:2409.16735).
* **GE-IFRVFL-CIL**: M. A. Ganaie, M. Sajid, A. K. Malik, M. Tanveer, IEEE TNNLS, 2024 (doi:10.1109/TNNLS.2024.3353531).
* **IF-RVFL**: the intuitionistic-fuzzy RVFL, i.e., GE-IFRVFL-CIL without graph embedding and class weights.

## Demo

```python
from aig_ifrvfl import make_variant

model = make_variant("AIG-IFRVFL (tuned)", random_state=0)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
scores = model.decision_function(X_test)
```

`AIGIFRVFL` is a scikit-learn estimator, so `clone`, `Pipeline` and `GridSearchCV` work. Default hyper-parameters of
the `AIG-IFRVFL (tuned)` variant: 100 hidden nodes, tanh activation, regularisation `lam = 0.1`, `alpha = beta =
gamma = 1`, minimum ball size `n_min = 10`, adaptive purity threshold `tau0 = 0.6`, `kappa = 0.3`,
`tau in [0.55, 0.95]`, output-layer intercept, argmax decision. In the experiments `lam`, the number of hidden nodes,
`n_max`, `beta` and `gamma` are tuned inside the training folds (see `run_experiments.py`).

## Reproducing the experiments

```
pip install -r requirements.txt
python download_keel.py                  # 34 KEEL datasets and the heart-failure data -> data/
python test_aig_ifrvfl.py                # unit tests, about 1 min
python run_experiments.py --ablations    # main comparison and ablations -> results/main/
python run_noise.py                      # label-noise study (0, 5, 10, 20 % random flips) -> results/noise/
python run_sensitivity.py                # parameter effect and ball-parameter sensitivity -> results/sensitivity/
python run_application.py                # heart-failure mortality prediction -> results/application/
run_full_offline.bat                     # all experiments of the proposed AIG-IFRVFL (GIF), offline (see RUN_OFFLINE.md)
python make_figures.py                   # figures -> results/main/figures/
```

`python run_experiments.py --mode quick` runs a short smoke test. Runs are check-pointed per dataset and resume when
restarted.

Protocol: stratified 10-fold cross-validation with min-max normalised features; inside every training fold, each
model is tuned by a stratified 3-fold random search with 20 configurations, selected by G-mean. Imputation,
normalisation, class weights and ball construction are fitted on the training folds only. Metrics: accuracy,
AUC = (1 + TPR - FPR) / 2, F-measure, G-mean1 = sqrt(TPR * TNR) and G-mean2 = sqrt(precision * recall), with the
minority class as the positive class; the threshold-free minority ROC-AUC and PR-AUC are also recorded.

Compared models: RVFL, class-weighted RVFL, GB-RVFL, IF-RVFL and GE-IFRVFL-CIL (RVFL family), and logistic
regression, RBF SVM, random forest, extra trees, AdaBoost, XGBoost, LightGBM and CatBoost (standard machine-learning
algorithms, without class weights or re-sampling).

Test environment: Windows 11, 8-core CPU, no GPU; Python 3.13, NumPy 2.2, SciPy 1.16, scikit-learn 1.7,
pandas 2.3, imbalanced-learn 0.14, XGBoost 3.4, LightGBM 4.7, CatBoost 1.2. On this machine the main comparison
takes about 4.5 hours, the noise study about 4.5 hours, and the sensitivity and application studies a few minutes.

## Results

The `results/` folder contains the raw per-fold results (`main_results.csv`) of every study, summary tables,
statistical tests (Friedman, Iman-Davenport, Nemenyi, Wilcoxon-Holm, win/tie/loss), figures and a `REPORT.md` for
each study. On 34 datasets AIG-IFRVFL has the best mean AUC (81.70 %) and G-mean1 (78.69 %) of 14 models and
significantly outperforms GB-RVFL, IF-RVFL, GE-IFRVFL-CIL and the eight machine-learning algorithms on these metrics;
the unweighted algorithms are more accurate. AIG-IFRVFL is statistically tied with the class-weighted RVFL. The
ablations show that its gains come from sample-level training; the intuitionistic-fuzzy weights do not improve any
metric, neither on clean data nor under label noise.

## Files

| File | Description |
|---|---|
| `aig_ifrvfl.py` | AIG-IFRVFL model: granular-ball construction, intuitionistic-fuzzy layer, weighted RVFL |
| `competitors.py` | Re-implementations of GB-RVFL, IF-RVFL and GE-IFRVFL-CIL |
| `experiment_utils.py` | KEEL loader, metrics, Friedman / Nemenyi / Wilcoxon-Holm tests |
| `run_experiments.py` | Main cross-validation comparison and component ablations |
| `run_noise.py` | Label-noise robustness study |
| `run_sensitivity.py` | Parameter effect and sensitivity to the ball-construction parameters |
| `run_application.py` | Cardiovascular application (heart-failure mortality) |
| `make_figures.py` | Figures from a results folder |
| `download_keel.py` | Downloads the 34 KEEL datasets and the heart-failure dataset |
| `test_aig_ifrvfl.py` | Unit tests (closed-form leave-one-out, threshold search, competitors, API) |
| `results/` | Raw results, tables, statistical tests and figures of all experiments |

## Remarks

The datasets are not redistributed here; `download_keel.py` fetches them from the KEEL and UCI repositories. Please
report bugs to the contacts below.

## Contact

Pratik Yadav (pratikyadav269@gmail.com) and Dr. Anoop Kumar Tiwari (dranoop@cuh.ac.in), Central University of
Haryana, India.
