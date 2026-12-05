"""
Shared helpers for the AIG-IFRVFL experiments.

* KEEL .dat loading (nominal attributes one-hot encoded, '?' kept as NaN so that
  imputation can happen inside the training fold).
* Imbalance metrics computed for the MINORITY class explicitly (never "the class
  with the larger label").
* Rank statistics: Friedman + Iman-Davenport, Nemenyi CD, Wilcoxon + Holm.
"""
from __future__ import annotations

import glob
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata, studentized_range
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score,
                             matthews_corrcoef, recall_score, roc_auc_score)


# ----------------------------------------------------------------------------- data
def read_keel(path):
    """Parse one KEEL .dat file -> (X float array with NaN for '?', y string array)."""
    attrs, rows, in_data = [], [], False
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("%"):
                continue
            low = line.lower()
            if low.startswith("@attribute"):
                body = line[len("@attribute"):].strip()
                if "{" in body:
                    name = body[:body.index("{")].strip()
                    attrs.append((name, "nominal"))
                else:
                    attrs.append((body.split()[0], "numeric"))
            elif low.startswith("@data"):
                in_data = True
            elif in_data:
                rows.append([v.strip() for v in line.split(",")])
    df = pd.DataFrame(rows, columns=[a[0] for a in attrs]).replace("?", np.nan)
    y = df.pop(attrs[-1][0]).str.strip().values
    feats = []
    for name, kind in attrs[:-1]:
        col = df[name]
        if kind == "numeric":
            feats.append(pd.to_numeric(col, errors="coerce").rename(name))
        else:
            feats.append(pd.get_dummies(col, prefix=name, dtype=float))
    X = pd.concat(feats, axis=1).values.astype(float)
    return X, y


def load_keel_dir(folder, skip_partitions=True):
    """All *.dat files of a folder, sorted by name. KEEL '-tra'/'-tst' partitions are skipped."""
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, "*.dat"))):
        name = Path(f).stem
        if skip_partitions and re.search(r"(-\d+-\d+(tra|tst)|-(tra|tst))$", name):
            continue
        out[name] = read_keel(f)
    return out


def describe(datasets):
    rows = []
    for k, (X, y) in datasets.items():
        cls, cnt = np.unique(y, return_counts=True)
        rows.append(dict(dataset=k, N=len(y), d=X.shape[1], C=len(cls), minority=cls[np.argmin(cnt)],
                         n_minority=int(cnt.min()), IR=round(cnt.max() / cnt.min(), 2),
                         missing=int(np.isnan(X).sum())))
    return pd.DataFrame(rows).sort_values("IR").reset_index(drop=True)


def find_duplicate_datasets(datasets):
    """Pairs of datasets with identical shape and identical sorted feature values (e.g. imblearn
    'ecoli' == KEEL 'ecoli3'); a duplicate counts twice in rank statistics."""
    sig = {}
    for k, (X, y) in datasets.items():
        key = (X.shape, tuple(np.unique(y, return_counts=True)[1].tolist()), round(float(np.nansum(X)), 4))
        sig.setdefault(key, []).append(k)
    return [v for v in sig.values() if len(v) > 1]


# --------------------------------------------------------------------------- metrics
def gmean_score(y_true, y_pred):
    rec = recall_score(y_true, y_pred, average=None, zero_division=0)
    return float(np.prod(rec) ** (1.0 / len(rec)))


def minority_scores(est, X, minority):
    """Continuous minority score: o_min(x) - max_{c != min} o_c(x) (or the signed binary score)."""
    classes = list(est.classes_)
    k = classes.index(minority)
    if hasattr(est, "decision_function"):
        S = np.asarray(est.decision_function(X))
        if S.ndim == 1:                                        # sklearn binary: positive => classes_[1]
            return S if k == 1 else -S
    else:
        S = np.asarray(est.predict_proba(X))
    return S[:, k] - np.delete(S, k, axis=1).max(axis=1)


def evaluate(est, X_te, y_te, minority):
    y_pred = est.predict(X_te)
    s = minority_scores(est, X_te, minority)
    y_bin = (np.asarray(y_te) == minority).astype(int)
    p_bin = (np.asarray(y_pred) == minority).astype(int)
    tp = int(((p_bin == 1) & (y_bin == 1)).sum()); fp = int(((p_bin == 1) & (y_bin == 0)).sum())
    fn = int(((p_bin == 0) & (y_bin == 1)).sum()); tn = int(((p_bin == 0) & (y_bin == 0)).sum())
    both = 0 < y_bin.sum() < len(y_bin)
    rec, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    return {"accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
            "auc": (1.0 + rec - (1.0 - spec)) / 2.0,                    # (1 + TPR - FPR) / 2
            "f_measure": 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0,
            "gmean1": float(np.sqrt(spec * rec)),
            "gmean2": float(np.sqrt(prec * rec)),
            "balanced_accuracy": balanced_accuracy_score(y_te, y_pred),
            "gmean": gmean_score(y_te, y_pred),
            "f1_macro": f1_score(y_te, y_pred, average="macro", zero_division=0),
            "f1_minority": f1_score(y_bin, p_bin, zero_division=0),
            "recall_minority": tp / max(tp + fn, 1),
            "specificity": tn / max(tn + fp, 1),
            "mcc": matthews_corrcoef(y_te, y_pred),
            "pr_auc_minority": average_precision_score(y_bin, s) if y_bin.any() else np.nan,
            "roc_auc_minority": roc_auc_score(y_bin, s) if both else np.nan,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


# metrics of the comparison (minority class = positive class): accuracy, AUC = (1 + TPR - FPR) / 2,
# F-measure, G-mean1 = sqrt(specificity * recall), G-mean2 = sqrt(precision * recall)
METRICS = ["accuracy", "auc", "f_measure", "gmean1", "gmean2", "pr_auc_minority", "roc_auc_minority"]
# NOTE: "auc" is the single-threshold AUC (1 + TPR - FPR) / 2, i.e. the balanced accuracy of the binary
# decision; it is labelled "BAcc" to avoid confusing it with the threshold-free ROC-AUC ("roc_auc_minority").
METRIC_LABEL = {"accuracy": "Accuracy", "auc": "BAcc", "f_measure": "F-measure", "gmean1": "G-mean1",
                "gmean2": "G-mean2", "balanced_accuracy": "Balanced accuracy", "gmean": "G-mean",
                "f1_minority": "Minority F1", "mcc": "MCC", "pr_auc_minority": "Minority PR-AUC",
                "roc_auc_minority": "ROC-AUC"}


# ------------------------------------------------------------------------ statistics
def dataset_means(res, metric, models):
    return res.groupby(["dataset", "model"])[metric].mean().unstack()[models].dropna()


def average_ranks(scores):
    ranks = scores.apply(lambda r: pd.Series(rankdata(-r.values), index=r.index), axis=1)
    return ranks.mean().sort_values()


def friedman_iman_davenport(scores):
    N, k = scores.shape
    chi2, p_chi = stats.friedmanchisquare(*[scores[c].values for c in scores.columns])
    denom = N * (k - 1) - chi2
    F = (N - 1) * chi2 / denom if denom > 0 else np.inf
    p_F = stats.f.sf(F, k - 1, (k - 1) * (N - 1)) if np.isfinite(F) else 0.0
    return dict(N=N, k=k, chi2=chi2, p_chi2=p_chi, F_ID=F, p_ID=p_F)


def nemenyi_cd(k, N, alpha=0.05):
    q = studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return q * np.sqrt(k * (k + 1) / (6.0 * N))


def holm(pvals):
    p = np.asarray(pvals, float); order = np.argsort(p); m = len(p)
    adj = np.empty(m); running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx])); adj[idx] = running
    return adj


def wilcoxon_vs(scores, ref):
    rows = []
    for c in scores.columns:
        if c == ref:
            continue
        diff = scores[ref] - scores[c]
        wins, losses = int((diff > 1e-12).sum()), int((diff < -1e-12).sum())
        p = 1.0 if np.allclose(diff, 0) else stats.wilcoxon(scores[ref], scores[c], zero_method="zsplit").pvalue
        rows.append(dict(competitor=c, mean_diff=diff.mean(), wins=wins, ties=len(diff) - wins - losses,
                         losses=losses, p=p))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p.values)
    out["significant@0.05"] = out.p_holm < 0.05
    return out.sort_values("p_holm")
