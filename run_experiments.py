"""
Nested repeated cross-validation of AIG-IFRVFL and baselines on KEEL data.

    python run_experiments.py --mode quick                       # smoke test (minutes)
    python run_experiments.py --ablations                        # 10-fold CV, N_ITER = 20, + component ablations
    python run_experiments.py --ablations --candidate --balanced # + LOO-IF model and class-balanced baselines

The KEEL .dat files are read from ./data (override with --data).

Protocol (identical for every model)
* outer: stratified 10-fold CV; inner: stratified 3-fold RandomizedSearchCV with the same budget N_ITER,
  selection criterion G-mean.  Features are min-max normalised; all preprocessing (imputation, scaling,
  class weights, ball construction) is fitted on the training fold only.
* results are check-pointed to <out>/main_results.csv after every dataset; rerunning resumes.
* outputs: per-dataset tables, average ranks, Friedman/Iman-Davenport, Nemenyi CD (diagram),
  Wilcoxon signed-rank vs the reference model with Holm correction, runtime, selected parameters.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid, RandomizedSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.metrics import make_scorer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from imblearn.ensemble import RUSBoostClassifier
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

from aig_ifrvfl import LOO_LAMBDAS, SeedEnsemble, make_variant
from competitors import GBRVFL, GEIFRVFLCIL, IFRVFL
from experiment_utils import (METRIC_LABEL, METRICS, average_ranks, dataset_means, describe, evaluate,
                              find_duplicate_datasets, friedman_iman_davenport, gmean_score, load_keel_dir,
                              nemenyi_cd, wilcoxon_vs)

MODES = {  # outer splits, repeats, inner splits, n_iter, max datasets
    "quick": (3, 1, 2, 3, 4),
    "cv10": (10, 1, 3, 20, None),
    "cv10x5": (10, 5, 3, 20, None),     # 5 x stratified 10-fold CV (variance of the comparison over partitions)
}
SCORER = make_scorer(gmean_score)

# ------------------------------------------------------------------ search spaces
RVFL_SPACE = {"lam": [1e-2, 1e-1, 1.0, 10.0, 100.0], "hidden_units": [50, 100, 200]}
GB_SPACE = {"n_min": [3, 5, 10], "n_max": [None, 20, 50, 100]}
ADAPT_TAU = {"tau0": [0.5, 0.6, 0.7], "kappa": [0.1, 0.2, 0.3], "tau_min": [0.5], "tau_max": [0.9, 1.0]}
# Search space of the proposed model: regularisation, width, resolution floor and the two IF exponents.
# Ball-construction thresholds keep their defaults so that the space stays comparable in size to the
# baselines' under the common random-search budget N_ITER; the G-mean threshold is evaluated as an ablation.
TUNED_SPACE = {**RVFL_SPACE, "n_max": [None, 50], "beta": [0.0, 1.0], "consistency": [0.0, 1.0]}

# published competitors (competitors.py): grids follow the ranges of the original papers, thinned so that the
# common budget N_ITER covers a comparable fraction of every space
COMP_C = [1e-4, 1e-2, 1.0, 1e2, 1e4]
COMP_H = [23, 63, 103, 203]
COMP_MU = [2 ** -3, 2 ** -1, 2.0, 8.0]
COMPETITORS = ["GB-RVFL", "IF-RVFL", "GE-IFRVFL-CIL"]

# name -> (variant, fixed overrides, search space)
RVFL_MODELS = {
    "RVFL":                ("RVFL", {}, RVFL_SPACE),
    "CW-RVFL":             ("CW-RVFL", {}, {**RVFL_SPACE, "alpha": [0.5, 1.0, 2.0]}),
    "AIG-IFRVFL (tuned)":  ("AIG-IFRVFL (tuned)", {}, TUNED_SPACE),
}
ABLATION_MODELS = {   # one component of the proposed model changed; same space otherwise
    "AIG tuned + threshold":   ("AIG-IFRVFL (tuned)", {}, {**TUNED_SPACE, "threshold": ["argmax", "auto"]}),
    "AIG tuned - bias":        ("AIG-IFRVFL (tuned)", {"output_bias": False}, TUNED_SPACE),
    "AIG tuned - consistency": ("AIG-IFRVFL (tuned)", {}, {**TUNED_SPACE, "consistency": [0.0]}),
    "AIG tuned - reliability": ("AIG-IFRVFL (tuned)", {}, {**TUNED_SPACE, "beta": [0.0]}),
    "AIG tuned - IF":          ("AIG-IFRVFL (tuned)", {}, {**TUNED_SPACE, "beta": [0.0], "consistency": [0.0]}),
    "AIG tuned - samples":     ("AIG-IFRVFL (tuned)", {"fit_on": "centers"}, TUNED_SPACE),
}
# candidate replacements of the IF layer: granular IF (ball membership with leave-one-out-trusted counts, trust
# recomputed over three self-consistent rounds) and per-sample LOO membership; hesitation from the ball ambiguity
LOO_SPACE = {**RVFL_SPACE, "n_max": [None, 50], "temperature": [0.25, 0.5, 1.0]}
PREVIOUS = "AIG-IFRVFL (GIF)"          # the earlier granular-ball model, now a baseline / ablation
CANDIDATE_MODELS = {
    PREVIOUS:               ("AIG-IFRVFL (GIF)", {}, LOO_SPACE),
    "AIG GIF - hesitation": ("AIG-IFRVFL (GIF)", {"hesitation": False}, LOO_SPACE),
    "AIG GIF - LOO trust":  ("AIG-IFRVFL (GIF)", {"loo_trust": False}, LOO_SPACE),
    "AIG GIF entropy hesitation": ("AIG-IFRVFL (GIF)", {"hesitation_source": "entropy"}, LOO_SPACE),
    "AIG GIF + entropy damping":  ("AIG-IFRVFL (GIF)", {"entropy_damping": 0.5}, LOO_SPACE),
    "AIG GIF - iteration":  ("AIG-IFRVFL (GIF)", {"trust_iterations": 1}, LOO_SPACE),
    "AIG GIF + refurbishment": ("AIG-IFRVFL (GIF)", {"refurbish": True}, LOO_SPACE),
    "AIG GIF q=2 (Pythagorean)": ("AIG-IFRVFL (GIF)", {"q_rung": 2.0}, LOO_SPACE),
    "AIG GIF q=3 (Fermatean)":   ("AIG-IFRVFL (GIF)", {"q_rung": 3.0}, LOO_SPACE),
    "AIG-IFRVFL (LOO)":     ("AIG-IFRVFL (LOO)", {}, LOO_SPACE),
    "AIG LOO - hesitation": ("AIG-IFRVFL (LOO)", {"hesitation": False}, LOO_SPACE),
    # candidate improvements of the proposed model (an optional 4th entry = size of a random-seed ensemble)
    "AIG GIF + threshold":  ("AIG-IFRVFL (GIF)", {}, {**LOO_SPACE, "threshold": ["argmax", "auto"]}),
    "AIG GIF ensemble x5":  ("AIG-IFRVFL (GIF)", {}, LOO_SPACE, 5),
    "AIG GIF wide grid":    ("AIG-IFRVFL (GIF)", {}, {"lam": [1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3],
                                                     "hidden_units": [100, 200, 500, 1000], "n_max": [None, 50],
                                                     "temperature": [0.25, 0.5, 1.0]}),
    "AIG GIF focused grid": ("AIG-IFRVFL (GIF)", {"n_max": 50, "temperature": 0.25},
                             {"lam": [1e-2, 1e-1, 1.0, 10.0, 100.0], "hidden_units": [50, 100, 200, 500]}),
    "AIG GIF ensemble x5 + threshold": ("AIG-IFRVFL (GIF)", {}, {**LOO_SPACE, "threshold": ["argmax", "auto"]}, 5),
    # closed-form model selection: lam chosen inside the model by the exact leave-one-out G-mean (with threshold)
    "AIG GIF LOO-select": ("AIG-IFRVFL (GIF)", {"loo_select": [1e-2, 1e-1, 1.0, 10.0, 100.0], "threshold": "auto"},
                           {"hidden_units": [50, 100, 200, 500], "n_max": [None, 50], "temperature": [0.25, 0.5, 1.0]}),
    "AIG GIF LOO-select ensemble x5": ("AIG-IFRVFL (GIF)", {"loo_select": [1e-2, 1e-1, 1.0, 10.0, 100.0], "threshold": "auto"},
                                       {"hidden_units": [50, 100, 200, 500], "n_max": [None, 50],
                                        "temperature": [0.25, 0.5, 1.0]}, 5),
}
# matched controls of the proposed model: the class-weighted RVFL with the same intercept, threshold option and
# random-seed ensemble, so that a gain of the proposed model cannot come from these shared ingredients
CONTROL_MODELS = {
    "CW-RVFL + bias":       ("CW-RVFL", {"output_bias": True}, {**RVFL_SPACE, "alpha": [0.5, 1.0, 2.0]}),
    "CW-RVFL + threshold":  ("CW-RVFL", {"output_bias": True},
                             {**RVFL_SPACE, "alpha": [0.5, 1.0, 2.0], "threshold": ["argmax", "auto"]}),
    "CW-RVFL ensemble x5":  ("CW-RVFL", {"output_bias": True}, {**RVFL_SPACE, "alpha": [0.5, 1.0, 2.0]}, 5),
    "CW-RVFL ensemble x5 + threshold": ("CW-RVFL", {"output_bias": True},
                                        {**RVFL_SPACE, "alpha": [0.5, 1.0, 2.0], "threshold": ["argmax", "auto"]}, 5),
    "CW-RVFL LOO-select":  ("CW-RVFL", {"output_bias": True, "fit_on": "samples", "loo_select": [1e-2, 1e-1, 1.0, 10.0, 100.0],
                                        "alpha_grid": [0.5, 1.0, 2.0], "threshold": "auto"},
                            {"hidden_units": [50, 100, 200, 500]}),
    "CW-RVFL LOO-select ensemble x5": ("CW-RVFL", {"output_bias": True, "fit_on": "samples", "loo_select": [1e-2, 1e-1, 1.0, 10.0, 100.0],
                                                   "alpha_grid": [0.5, 1.0, 2.0], "threshold": "auto"},
                                       {"hidden_units": [50, 100, 200, 500]}, 5),
}
# ------------------------------------------------------------------ proposed model: CS-LOO-RVFL
# Only the hidden-layer width is searched by the common inner CV; lam, the class-cost exponent alpha and the
# threshold are selected inside the model by exact leave-one-out.  Each ablation removes one ingredient.
PROPOSED = "CS-LOO-RVFL"
REFERENCE = PROPOSED
WIDTHS = {"hidden_units": [50, 100, 200, 500]}
LOO_FIX = {"loo_select": list(LOO_LAMBDAS), "alpha_grid": [0.5, 1.0, 2.0], "threshold": "auto"}
PROPOSED_MODELS = {
    PROPOSED:                         ("CS-LOO-RVFL", {}, WIDTHS, 5),
    "CS-LOO - ensemble":              ("CS-LOO-RVFL", {}, WIDTHS),
    "CS-LOO - LOO selection":         ("CW-RVFL", {"output_bias": True},
                                       {**RVFL_SPACE, "hidden_units": [50, 100, 200, 500], "alpha": [0.5, 1.0, 2.0],
                                        "threshold": ["argmax", "auto"]}, 5),
    "CS-LOO - threshold":             ("CS-LOO-RVFL", {"threshold": "argmax"}, WIDTHS, 5),
    "CS-LOO - cost selection":        ("CS-LOO-RVFL", {"alpha_grid": None}, WIDTHS, 5),
    "CS-LOO - class cost":            ("CS-LOO-RVFL", {"alpha": 0.0, "alpha_grid": None}, WIDTHS, 5),
    "CS-LOO + granular IF":           ("AIG-IFRVFL (GIF)", LOO_FIX,
                                       {**WIDTHS, "n_max": [None, 50], "temperature": [0.25, 0.5, 1.0]}, 5),
}

ABLATION_MEANING = {
    "CS-LOO - ensemble": "single network instead of the five-seed ensemble",
    "CS-LOO - LOO selection": "lam, alpha and threshold tuned by the inner 3-fold random search instead of exact LOO",
    "CS-LOO - threshold": "argmax decision (LOO selects lam and alpha only)",
    "CS-LOO - cost selection": "class-cost exponent fixed at alpha = 1 (inverse class frequency)",
    "CS-LOO - class cost": "no class cost (alpha = 0); imbalance handled by the LOO threshold only",
    "CS-LOO + granular IF": "granular-ball intuitionistic-fuzzy trust weights added (the earlier AIG-IFRVFL layer)",
    "AIG tuned + threshold": "LOO G-mean threshold added to the search",
    "AIG tuned - bias": "no output-layer intercept",
    "AIG tuned - consistency": "gamma = 0 (no label-consistency weight)",
    "AIG tuned - reliability": "beta = 0 (no IF reliability Q)",
    "AIG tuned - IF": "beta = gamma = 0 (no intuitionistic-fuzzy weighting; rarity weights only)",
    "AIG tuned - samples": "RVFL trained on ball centres instead of samples",
    "AIG LOO - hesitation": "LOO membership without ball hesitation",
    "AIG GIF - hesitation": "granular IF without ball hesitation",
    "AIG GIF - LOO trust": "ball IF with unit counts (Definition 1) instead of LOO-trusted counts",
    "AIG GIF entropy hesitation": "hesitation from the ball's membership entropy instead of its geometry",
    "AIG GIF + entropy damping": "weights also damped by the Szmidt-Kacprzyk IF entropy (0.5)",
    "AIG GIF - iteration": "single pass of the leave-one-out trust instead of three self-consistent rounds",
    "AIG GIF + refurbishment": "IF label refurbishment: non-membership moved to the other class's target",
    "AIG GIF + threshold": "exact leave-one-out G-mean threshold added to the search",
    "AIG GIF ensemble x5": "average of five copies with different random hidden layers",
    "AIG GIF ensemble x5 + threshold": "five-seed ensemble with the LOO G-mean threshold in the search",
    "CW-RVFL + bias": "matched control: class-weighted RVFL with output intercept",
    "AIG GIF LOO-select": "lam and threshold selected inside the model by exact leave-one-out G-mean",
    "AIG GIF LOO-select ensemble x5": "five-seed ensemble of the LOO-select model",
    "CW-RVFL LOO-select": "matched control: class-weighted RVFL with the same LOO selection of lam, alpha, threshold",
    "CW-RVFL LOO-select ensemble x5": "matched control: five-seed ensemble of CW-RVFL LOO-select",
    "CW-RVFL + threshold": "matched control: class-weighted RVFL with intercept and LOO G-mean threshold",
    "CW-RVFL ensemble x5": "matched control: five-seed ensemble of the class-weighted RVFL",
    "CW-RVFL ensemble x5 + threshold": "matched control: five-seed class-weighted RVFL ensemble with threshold",
    "AIG GIF wide grid": "search space with up to 1000 hidden units and lam up to 1000",
    "AIG GIF focused grid": "ball settings fixed (n_max 50, temperature 0.25); full lam x hidden-unit grid searched",
    "AIG GIF q=2 (Pythagorean)": "q-rung orthopair triple with q = 2 (Pythagorean) instead of q = 1 (intuitionistic)",
    "AIG GIF q=3 (Fermatean)": "q-rung orthopair triple with q = 3 (Fermatean) instead of q = 1 (intuitionistic)",
    "AIG-IFRVFL (LOO)": "per-sample LOO membership instead of the granular (ball) membership",
}


def with_imputer(est):
    """Training-fold median imputation and min-max normalisation in front of every model."""
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", MinMaxScaler()), ("clf", est)])


# standard machine-learning baselines (no class weighting or resampling); grids as in Xie et al. (2026) for
# LR / SVM (C in 10^-5..10^5, Gaussian width sigma in 2^-5..2^5, gamma = 1 / sigma^2)
POW10 = [10.0 ** i for i in range(-5, 6)]
SVM_GAMMA = [2.0 ** (-2 * i) for i in range(-5, 6)]
TREE_SPACE = {"max_depth": [None, 10, 20], "min_samples_leaf": [1, 3, 5], "max_features": ["sqrt", 0.5]}
ML_BASELINES = ["SVM-RBF", "LR", "RF", "Extra Trees", "AdaBoost", "XGBoost", "LightGBM", "CatBoost"]
# the same algorithms with class-balanced weights (supplementary comparison)
ML_BALANCED = [f"{m} (balanced)" for m in ML_BASELINES]
BALANCED_PARAMS = {"SVM-RBF": dict(class_weight="balanced"), "LR": dict(class_weight="balanced"),
                   "RF": dict(class_weight="balanced"), "Extra Trees": dict(class_weight="balanced"),
                   "LightGBM": dict(class_weight="balanced"), "CatBoost": dict(auto_class_weights="Balanced")}


# imbalance-specific learners (imbalanced-learn): under-sampling ensembles and, as an over-sampling reference,
# SMOTE in front of the RBF SVM / LightGBM (SMOTE is fitted inside every training fold only)
IMB_COMPETITORS = ["Balanced RF", "EasyEnsemble", "RUSBoost", "SMOTE-SVM", "SMOTE-LightGBM"]


class SafeRUSBoost(RUSBoostClassifier):
    """RUSBoost that, when the first weak learner is no better than chance (possible with only a handful of
    minority samples in the under-sampled set), refits once with an unpruned base tree instead of failing."""
    def fit(self, X, y, sample_weight=None):
        try:
            return super().fit(X, y, sample_weight)
        except ValueError as exc:
            if "worse than random" not in str(exc):
                raise
            self.estimator.set_params(max_depth=None)
            return super().fit(X, y, sample_weight)


class BalancedAdaBoost(AdaBoostClassifier):
    """AdaBoost with class-balanced initial sample weights."""
    def fit(self, X, y, sample_weight=None):
        return super().fit(X, y, sample_weight=compute_sample_weight("balanced", y)
                           if sample_weight is None else sample_weight)


class BalancedXGB(XGBClassifier):
    """XGBoost with class-balanced sample weights."""
    def fit(self, X, y, **kw):
        kw.setdefault("sample_weight", compute_sample_weight("balanced", y))
        return super().fit(X, y, **kw)


class SafeSMOTE(SMOTE):
    """SMOTE whose number of neighbours is capped by the minority size of the (inner) training fold."""
    def _fit_resample(self, X, y):
        k = self.k_neighbors
        self.k_neighbors = int(max(1, min(k, np.bincount(np.unique(y, return_inverse=True)[1]).min() - 1)))
        try:
            return super()._fit_resample(X, y)
        finally:
            self.k_neighbors = k


def prefixed(space):
    return {f"clf__{k}": v for k, v in space.items()}


def build_model(name, seed, all_models):
    """(estimator, search space). Every estimator is wrapped in a training-fold median imputer."""
    if name in all_models:
        variant, fixed, space, *ensemble = all_models[name]
        est = make_variant(variant, random_state=seed, standardize=False, **fixed)
        if ensemble and ensemble[0] > 1:
            est, space = SeedEnsemble(est, ensemble[0]), {f"estimator__{k}": v for k, v in space.items()}
        return with_imputer(est), prefixed(space)
    if name.endswith(" (balanced)"):
        base = name[: -len(" (balanced)")]
        est, space = build_model(base, seed, all_models)
        clf = est.steps[-1][1]
        if base == "AdaBoost":
            clf = BalancedAdaBoost(**clf.get_params())
        elif base == "XGBoost":
            clf = BalancedXGB(**clf.get_params())
        else:
            clf.set_params(**BALANCED_PARAMS[base])
        est.steps[-1] = ("clf", clf)
        return est, space
    if name == "Balanced RF":
        from imblearn.ensemble import BalancedRandomForestClassifier
        est = BalancedRandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1, sampling_strategy="all",
                                             replacement=True, bootstrap=False)
        return with_imputer(est), prefixed(TREE_SPACE)
    if name == "EasyEnsemble":
        from imblearn.ensemble import EasyEnsembleClassifier
        return with_imputer(EasyEnsembleClassifier(random_state=seed, n_jobs=1)), prefixed(
            {"n_estimators": [10, 20, 40]})
    if name == "RUSBoost":
        from sklearn.tree import DecisionTreeClassifier
        est = SafeRUSBoost(estimator=DecisionTreeClassifier(max_depth=3), random_state=seed)
        return with_imputer(est), prefixed({"n_estimators": [50, 100, 200, 400], "learning_rate": [0.01, 0.1, 0.5, 1.0],
                                            "estimator__max_depth": [2, 4, 8]})
    if name in ("SMOTE-SVM", "SMOTE-LightGBM"):
        from imblearn.pipeline import Pipeline as ImbPipeline
        base, base_space = build_model({"SMOTE-SVM": "SVM-RBF", "SMOTE-LightGBM": "LightGBM"}[name], seed, all_models)
        est = ImbPipeline([("impute", SimpleImputer(strategy="median")), ("scale", MinMaxScaler()),
                           ("smote", SafeSMOTE(random_state=seed)), ("clf", base.steps[-1][1])])
        return est, {**base_space, "smote__k_neighbors": [3, 5]}
    if name == "LR":
        return with_imputer(LogisticRegression(max_iter=5000)), prefixed({"C": POW10})
    if name == "SVM-RBF":
        return with_imputer(SVC(kernel="rbf", max_iter=200000)), prefixed({"C": POW10, "gamma": SVM_GAMMA})
    if name == "RF":
        return with_imputer(RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1)), prefixed(TREE_SPACE)
    if name == "Extra Trees":
        return with_imputer(ExtraTreesClassifier(n_estimators=300, random_state=seed, n_jobs=1)), prefixed(TREE_SPACE)
    if name == "AdaBoost":
        return with_imputer(AdaBoostClassifier(random_state=seed)), prefixed(
            {"n_estimators": [50, 100, 200, 400], "learning_rate": [0.01, 0.1, 0.5, 1.0]})
    if name == "XGBoost":
        from xgboost import XGBClassifier
        est = XGBClassifier(n_jobs=1, tree_method="hist", eval_metric="logloss", random_state=seed, verbosity=0)
        return with_imputer(est), prefixed({"n_estimators": [100, 300], "max_depth": [3, 6, 9],
                                            "learning_rate": [0.03, 0.1, 0.3], "subsample": [0.8, 1.0]})
    if name == "LightGBM":
        from lightgbm import LGBMClassifier
        est = LGBMClassifier(n_jobs=1, random_state=seed, verbose=-1)
        return with_imputer(est), prefixed({"n_estimators": [100, 300], "num_leaves": [15, 31, 63],
                                            "learning_rate": [0.03, 0.1, 0.3], "min_child_samples": [5, 10, 20]})
    if name == "CatBoost":
        from catboost import CatBoostClassifier
        est = CatBoostClassifier(verbose=0, thread_count=1, allow_writing_files=False, random_seed=seed)
        return with_imputer(est), prefixed({"iterations": [100, 300], "depth": [4, 6, 8],
                                            "learning_rate": [0.03, 0.1, 0.3]})
    if name == "GB-RVFL":
        est = GBRVFL(random_state=seed, standardize=False)
        return with_imputer(est), prefixed({"C": COMP_C, "hidden_units": COMP_H,
                                            "purity": [0.8, 0.85, 0.9, 0.95, 1.0], "activation": ["sigmoid", "relu"]})
    if name == "IF-RVFL":
        return with_imputer(IFRVFL(random_state=seed, standardize=False)), prefixed({"C": COMP_C, "mu": COMP_MU, "hidden_units": COMP_H})
    if name == "GE-IFRVFL-CIL":
        est = GEIFRVFLCIL(random_state=seed, standardize=False)
        return with_imputer(est), prefixed({"C": COMP_C, "mu": COMP_MU, "hidden_units": COMP_H,
                                            "theta": [1e-4, 1e-2, 1.0, 1e2]})
    raise KeyError(name)


def tune_and_evaluate(name, X_tr, y_tr, X_te, y_te, seed, n_iter, inner_splits, all_models):
    cls, cnt = np.unique(y_tr, return_counts=True)
    n_inner = int(min(inner_splits, cnt.min()))
    est, space = build_model(name, seed, all_models)
    inner = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    search = RandomizedSearchCV(est, space, n_iter=min(n_iter, len(ParameterGrid(space))), scoring=SCORER,
                                cv=inner, refit=True, random_state=seed, n_jobs=1, error_score=np.nan)
    t0 = time.perf_counter(); search.fit(X_tr, y_tr); tune_time = time.perf_counter() - t0
    t0 = time.perf_counter(); res = evaluate(search.best_estimator_, X_te, y_te, cls[np.argmin(cnt)])
    res["predict_time"] = time.perf_counter() - t0
    final = search.best_estimator_[-1]
    res.update(fit_time=search.refit_time_, tune_time=tune_time, inner_score=search.best_score_,
               n_balls=final.n_balls_ if hasattr(final, "balls_") else np.nan,
               params=json.dumps({k.replace("clf__", ""): v for k, v in search.best_params_.items()}, default=str))
    return res


def run_task(ds, X, y, rep, fold, tr, te, name, seed0, n_iter, inner_splits, all_models):
    seed = seed0 + 1000 * rep + fold
    row = dict(dataset=ds, repeat=rep, fold=fold, model=name, seed=seed)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            row.update(tune_and_evaluate(name, X[tr], y[tr], X[te], y[te], seed, n_iter, inner_splits, all_models))
        row["error"] = ""
    except Exception as exc:                                        # recorded, never silently dropped
        row["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return row


# ------------------------------------------------------------------ reporting
def cd_diagram(avg_rank, cd, title, path, highlight):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    avg_rank = avg_rank.sort_values(); k = len(avg_rank); names = list(avg_rank.index); r = avg_rank.values
    fig, ax = plt.subplots(figsize=(11, 0.3 * k + 1.8))
    ax.set_xlim(0.5, k + 0.5); ax.set_ylim(-((k + 1) // 2 + 0.8), 2.2); ax.axis("off")
    ax.plot([1, k], [0, 0], color="#52514e", lw=1)
    for t in range(1, k + 1):
        ax.plot([t, t], [0, 0.15], color="#52514e", lw=1)
        ax.text(t, 0.3, str(t), ha="center", va="bottom", fontsize=8, color="#52514e")
    half = (k + 1) // 2
    for i, (nm, rk) in enumerate(zip(names, r)):
        y, x_end, ha = (-(i + 1.2), 0.6, "right") if i < half else (-(k - i + 0.2), k + 0.4, "left")
        ax.plot([rk, rk], [0, y], color="#0b0b0b", lw=0.8); ax.plot([rk, x_end], [y, y], color="#0b0b0b", lw=0.8)
        ax.text(x_end + (-0.05 if ha == "right" else 0.05), y, f"{nm} ({rk:.2f})", ha=ha, va="center",
                fontsize=8, fontweight="bold" if nm == highlight else "normal")
    groups = []
    for i in range(k):
        j = i
        while j + 1 < k and r[j + 1] - r[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in groups):
            groups.append((i, j))
    for g, (i, j) in enumerate(groups):
        yb = -0.35 - 0.18 * g
        ax.plot([r[i] - 0.03, r[j] + 0.03], [yb, yb], color="#4a3aa7", lw=3, solid_capstyle="round")
    ax.plot([1, 1 + cd], [1.5, 1.5], color="#e34948", lw=2)
    ax.text(1 + cd / 2, 1.65, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)


def report(res, models, out, n_datasets):
    ok = res[res.error == ""].copy()
    lines = [f"# Results ({n_datasets} datasets, {len(ok)} successful outer tasks, "
             f"{(res.error != '').sum()} errors)\n"]
    for metric in ["accuracy", "auc", "f_measure", "gmean1", "gmean2"]:
        g = ok.groupby(["dataset", "model"])[metric]
        mean_t, std_t = g.mean().unstack()[models], g.std().unstack()[models]
        tab = mean_t.round(3).astype(str) + " ± " + std_t.round(3).astype(str)
        tab.loc["AVERAGE"] = mean_t.mean().round(4).astype(str)
        tab.T.to_csv(out / f"table_{metric}.csv")
    ranks, stat_rows = {}, []
    for metric in METRICS:
        S = dataset_means(ok, metric, models)
        ranks[METRIC_LABEL[metric]] = average_ranks(S)
        if len(S) >= 2 and S.shape[1] >= 3:
            fr = friedman_iman_davenport(S)
            stat_rows.append(dict(metric=METRIC_LABEL[metric], **fr, CD=nemenyi_cd(S.shape[1], S.shape[0]),
                                  best=ranks[METRIC_LABEL[metric]].index[0]))
            if REFERENCE in S:
                wilcoxon_vs(S, REFERENCE).to_csv(out / f"wilcoxon_{metric}.csv", index=False)
    R = pd.DataFrame(ranks).loc[models]; R["mean rank"] = R.mean(1); R = R.sort_values("mean rank")
    R.to_csv(out / "average_ranks.csv")
    stats_df = pd.DataFrame(stat_rows); stats_df.to_csv(out / "friedman_nemenyi.csv", index=False)
    means = ok.groupby("model")[METRICS + ["fit_time", "tune_time"]].mean().loc[R.index]
    means.to_csv(out / "overall_means.csv")
    for metric in ["accuracy", "auc"]:
        S = dataset_means(ok, metric, models)
        if len(S) >= 2 and S.shape[1] >= 3:
            cd_diagram(average_ranks(S), nemenyi_cd(S.shape[1], S.shape[0]),
                       f"Nemenyi CD diagram, {METRIC_LABEL[metric]} ({S.shape[0]} datasets, alpha = 0.05)",
                       out / f"cd_diagram_{metric}.png", REFERENCE)
    lines += ["## Mean over datasets\n", means.round(4).to_markdown(), "\n## Average ranks (lower = better)\n",
              R.round(2).to_markdown(), "\n## Friedman / Iman-Davenport / Nemenyi\n", stats_df.round(4).to_markdown()]
    if REFERENCE in models and (out / "wilcoxon_auc.csv").exists():   # tests need >= 2 datasets (not in one-dataset jobs)
        for metric in ["gmean1", "roc_auc_minority", "auc", "f_measure"]:
            w = pd.read_csv(out / f"wilcoxon_{metric}.csv")
            w.insert(1, "removed / differs by", w.competitor.map(ABLATION_MEANING).fillna(""))
            lines += [f"\n## Wilcoxon: {REFERENCE} vs each model, {METRIC_LABEL[metric]} (Holm)\n",
                      w.round(4).to_markdown(index=False)]
        sel = pd.json_normalize(ok.loc[ok.model == REFERENCE, "params"].map(json.loads))
        lines.append(f"\n## Hyper-parameters selected for {REFERENCE}\n")
        for col in sel.columns:
            lines.append(f"* `{col}`: {sel[col].astype(str).value_counts().to_dict()}")
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return means, R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=list(MODES), default="cv10")
    ap.add_argument("--data", default=str(Path(__file__).resolve().parent / "data"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--ablations", action="store_true")
    ap.add_argument("--candidate", action="store_true", help="add the LOO-IF model and its ablation")
    ap.add_argument("--balanced", action="store_true", help="add class-balanced versions of the ML baselines")
    ap.add_argument("--imbalance", action="store_true",
                    help="add matched CW-RVFL controls and imbalance-specific competitors (under-sampling, SMOTE)")
    ap.add_argument("--models", default=None, help="comma-separated subset")
    ap.add_argument("--repeat", type=int, default=None, help="run only this repeat of the outer CV (one CI job)")
    ap.add_argument("--only", default=None, help="comma-separated dataset names (run a subset, e.g. one CI job)")
    ap.add_argument("--report-only", action="store_true", help="skip training; only rebuild the report from main_results.csv")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    n_splits, n_repeats, inner_splits, n_iter, max_ds = MODES[a.mode]
    out = Path(a.out or ("results/main" if a.mode == "cv10" else f"results/{a.mode}"))
    out.mkdir(parents=True, exist_ok=True)
    all_models = {**RVFL_MODELS, **ABLATION_MODELS, **CANDIDATE_MODELS, **CONTROL_MODELS, **PROPOSED_MODELS}
    models = (ML_BASELINES + COMPETITORS + list(RVFL_MODELS) + (list(ABLATION_MODELS) if a.ablations else [])
              + (list(CANDIDATE_MODELS) if a.candidate else []) + (ML_BALANCED if a.balanced else [])
              + (list(CONTROL_MODELS) + IMB_COMPETITORS if a.imbalance else []))
    if a.models:
        models = [m for m in a.models.split(",") if m]

    datasets = {k: (X, np.unique(y, return_inverse=True)[1]) for k, (X, y) in load_keel_dir(a.data).items()}
    if max_ds:
        datasets = dict(list(datasets.items())[:max_ds])
    if a.only:
        wanted = [d for d in a.only.split(",") if d]
        missing = [d for d in wanted if d not in datasets]
        if missing:
            raise SystemExit(f"unknown datasets: {missing}")
        datasets = {d: datasets[d] for d in wanted}
    info = describe(datasets); info.to_csv(out / "datasets.csv", index=False)
    dups = find_duplicate_datasets(datasets)
    print(f"{len(datasets)} datasets from {a.data}" + (f"  DUPLICATES: {dups}" if dups else ""))

    main_csv = out / "main_results.csv"
    done = pd.read_csv(main_csv) if main_csv.exists() else pd.DataFrame()
    done_keys = set(zip(done.dataset, done.repeat, done.fold, done.model)) if len(done) else set()
    outer = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=a.seed)
    t_all = time.perf_counter()
    for ds, (X, y) in ({} if a.report_only else datasets).items():
        tasks = [(ds, X, y, *divmod(k, n_splits), tr, te, m, a.seed, n_iter, inner_splits, all_models)
                 for k, (tr, te) in enumerate(outer.split(X, y)) if a.repeat is None or k // n_splits == a.repeat for m in models
                 if (ds, *divmod(k, n_splits), m) not in done_keys]
        if not tasks:
            continue
        t0 = time.perf_counter()
        rows = pd.DataFrame(Parallel(n_jobs=a.jobs)(delayed(run_task)(*t) for t in tasks))
        rows.to_csv(main_csv, mode="a", header=not main_csv.exists(), index=False)
        n_err = (rows.error != "").sum()
        print(f"{ds:22s} {len(tasks):4d} tasks {time.perf_counter() - t0:7.1f}s" + (f"  {n_err} ERRORS" if n_err else ""),
              flush=True)
    print(f"finished in {(time.perf_counter() - t_all) / 60:.1f} min")

    res = pd.read_csv(main_csv); res["error"] = res["error"].fillna("")
    res = res[res.dataset.isin(datasets) & res.model.isin(models)]
    if (res.error != "").any():
        print(res.loc[res.error != "", ["dataset", "model", "fold", "error"]].to_string())
    means, ranks = report(res, models, out, len(datasets))
    pd.set_option("display.width", 220)
    print(means[["accuracy", "auc", "f_measure", "gmean1", "gmean2", "fit_time"]].round(4))
    print(ranks.round(2))
    print("report:", (out / "REPORT.md").resolve())


if __name__ == "__main__":
    main()
