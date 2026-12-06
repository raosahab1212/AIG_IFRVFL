"""
Study of the closed-form leave-one-out (LOO) selection inside CS-LOO-RVFL.

    python run_loo_study.py                      # all datasets in ./data -> results/loo_study
    python run_loo_study.py --only glass1,pima   # subset (one CI job per dataset)
    python run_loo_study.py --report-only        # rebuild the report from loo_study.csv

Outer stratified 10-fold CV; every quantity is measured on the clean test folds.
1. Selection quality.  For a single network with fixed width (100 hidden units) the ridge constant lam and the
   class-cost exponent alpha are chosen (a) by the exact LOO G-mean (the proposed rule), (b) by 3-fold and (c) by
   10-fold stratified CV on the same grid, and compared with (d) every fixed (lam, alpha) of the grid; the "oracle"
   is the fixed setting with the best mean test G-mean on the dataset (unattainable in practice).
2. Selection cost: wall time of (a), (b), (c).
3. Ensemble size: CS-LOO-RVFL with n = 1, 2, 3, 5, 10, 20 random hidden layers.
"""
from __future__ import annotations

import argparse
import itertools
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler

from aig_ifrvfl import LOO_LAMBDAS, make_cs_loo_rvfl, make_variant
from experiment_utils import evaluate, gmean_score, load_keel_dir

ALPHAS = (0.5, 1.0, 2.0)
WIDTH = 100
ENSEMBLE_SIZES = (1, 2, 3, 5, 10, 20)


def prep(X_tr, X_te):
    imp = SimpleImputer(strategy="median").fit(X_tr)
    sc = MinMaxScaler().fit(imp.transform(X_tr))
    return sc.transform(imp.transform(X_tr)), sc.transform(imp.transform(X_te))


def base(seed, **kw):
    return make_variant("CS-LOO-RVFL", hidden_units=WIDTH, standardize=False, random_state=seed, **kw)


def cv_select(X, y, k, seed):
    """(lam, alpha) maximising the k-fold CV G-mean (threshold chosen by LOO inside each training part)."""
    n_k = int(min(k, np.bincount(y).min()))
    cv = StratifiedKFold(n_splits=n_k, shuffle=True, random_state=seed)
    best = None
    for lam, a in itertools.product(LOO_LAMBDAS, ALPHAS):
        m0 = base(seed, loo_select=None, alpha_grid=None, lam=lam, alpha=a)
        s = np.mean([gmean_score(y[te], clone(m0).fit(X[tr], y[tr]).predict(X[te])) for tr, te in cv.split(X, y)])
        if best is None or s > best[0] + 1e-12:
            best = (s, lam, a)
    return best[1], best[2]


def run_fold(ds, X, y, fold, tr, te, seed):
    rows = []
    X_tr, X_te = prep(X[tr], X[te])
    y_tr, y_te = y[tr], y[te]
    minority = int(np.argmin(np.bincount(y)))

    def record(method, est, sel_time, **extra):
        r = evaluate(est, X_te, y_te, minority)
        rows.append(dict(dataset=ds, fold=fold, method=method, select_time=sel_time, **extra,
                         **{k: r[k] for k in ("gmean1", "roc_auc_minority", "auc", "f_measure", "pr_auc_minority")}))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for lam, a in itertools.product(LOO_LAMBDAS, ALPHAS):          # every fixed setting of the grid
            m = base(seed, loo_select=None, alpha_grid=None, lam=lam, alpha=a).fit(X_tr, y_tr)
            record(f"fixed lam={lam:g} alpha={a:g}", m, np.nan, lam=lam, alpha=a)
        t0 = time.perf_counter(); m = base(seed).fit(X_tr, y_tr); t = time.perf_counter() - t0
        record("LOO selection", m, t, lam=m.lam_, alpha=m.alpha_)
        for k in (3, 10):
            t0 = time.perf_counter(); lam, a = cv_select(X_tr, y_tr, k, seed)
            m = base(seed, loo_select=None, alpha_grid=None, lam=lam, alpha=a).fit(X_tr, y_tr)
            record(f"{k}-fold CV selection", m, time.perf_counter() - t0, lam=lam, alpha=a)
        for n in ENSEMBLE_SIZES:
            t0 = time.perf_counter()
            m = make_cs_loo_rvfl(n_ensemble=n, hidden_units=WIDTH, standardize=False, random_state=seed).fit(X_tr, y_tr)
            record(f"ensemble n={n}", m, time.perf_counter() - t0, n_ensemble=n)
    return rows


def report(R, out):
    lines = [f"# Closed-form LOO selection in CS-LOO-RVFL ({R.dataset.nunique()} datasets, 10-fold CV, "
             f"{WIDTH} hidden units)\n"]
    D = R.groupby(["dataset", "method"])[["gmean1", "roc_auc_minority", "select_time"]].mean().reset_index()
    fixed = D[D.method.str.startswith("fixed")]
    oracle = fixed.loc[fixed.groupby("dataset").gmean1.idxmax()].set_index("dataset")
    default = D[D.method == "fixed lam=0.1 alpha=1"].set_index("dataset")
    rows = []
    for meth in ["LOO selection", "3-fold CV selection", "10-fold CV selection"]:
        M = D[D.method == meth].set_index("dataset")
        regret = oracle.gmean1 - M.gmean1
        rows.append(dict(method=meth, gmean1=M.gmean1.mean(), roc_auc=M.roc_auc_minority.mean(),
                         regret_vs_oracle=regret.mean(), median_regret=regret.median(),
                         gain_vs_default=(M.gmean1 - default.gmean1).mean(),
                         select_time_s=M.select_time.mean()))
    rows.append(dict(method="oracle fixed setting (per dataset)", gmean1=oracle.gmean1.mean(),
                     roc_auc=oracle.roc_auc_minority.mean(), regret_vs_oracle=0.0, median_regret=0.0))
    rows.append(dict(method="default fixed setting (lam=0.1, alpha=1)", gmean1=default.gmean1.mean(),
                     roc_auc=default.roc_auc_minority.mean(),
                     regret_vs_oracle=(oracle.gmean1 - default.gmean1).mean()))
    T = pd.DataFrame(rows)
    T.to_csv(out / "selection_summary.csv", index=False)
    lines += ["## 1-2. Selection quality and cost (test G-mean; regret = oracle - method)\n", T.round(4).to_markdown(index=False)]
    from scipy.stats import wilcoxon
    L = D[D.method == "LOO selection"].set_index("dataset").gmean1
    for meth in ["3-fold CV selection", "10-fold CV selection"]:
        C = D[D.method == meth].set_index("dataset").gmean1
        d = (L - C).dropna()
        p = wilcoxon(d, zero_method="zsplit").pvalue if (d != 0).any() else 1.0
        lines.append(f"\nLOO minus {meth}: mean {d.mean():+.4f}, wins/ties/losses "
                     f"{(d > 1e-12).sum()}/{(d.abs() <= 1e-12).sum()}/{(d < -1e-12).sum()}, Wilcoxon p = {p:.4g}")
    E = D[D.method.str.startswith("ensemble")].copy()
    E["n"] = E.method.str.extract(r"n=(\d+)").astype(int)
    ES = E.groupby("n")[["gmean1", "roc_auc_minority", "select_time"]].mean()
    ES.to_csv(out / "ensemble_size.csv")
    lines += ["\n## 3. Ensemble size (mean over datasets)\n", ES.round(4).to_markdown()]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
        ax[0].plot(ES.index, ES.gmean1, "o-", color="#2a78d6", label="G-mean")
        ax[0].plot(ES.index, ES.roc_auc_minority, "s-", color="#e3742c", label="ROC-AUC")
        ax[0].set_xscale("log"); ax[0].set_xticks(ES.index); ax[0].set_xticklabels(ES.index)
        ax[0].set_xlabel("ensemble size"); ax[0].legend(frameon=False); ax[0].set_title("(a) ensemble size")
        ax[1].bar(range(3), T.select_time_s[:3], color=["#2a78d6", "#9aa0a6", "#5f6368"])
        ax[1].set_xticks(range(3)); ax[1].set_xticklabels(["LOO", "3-fold CV", "10-fold CV"])
        ax[1].set_ylabel("selection time per fit (s)"); ax[1].set_title("(b) selection cost")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out / f"fig_loo_study.{ext}", dpi=220, bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:                                   # figure is optional
        print("figure skipped:", exc)
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path(__file__).resolve().parent / "data"))
    ap.add_argument("--out", default="results/loo_study")
    ap.add_argument("--only", default=None)
    ap.add_argument("--mode", choices=["full", "quick"], default="full")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    csv = out / "loo_study.csv"
    if not a.report_only:
        datasets = {k: (X, np.unique(y, return_inverse=True)[1]) for k, (X, y) in load_keel_dir(a.data).items()}
        if a.only:
            datasets = {d: datasets[d] for d in a.only.split(",") if d}
        elif a.mode == "quick":
            datasets = dict(list(datasets.items())[:3])
        n_splits = 3 if a.mode == "quick" else 10
        tasks = [(ds, X, y, k, tr, te, a.seed + k) for ds, (X, y) in datasets.items()
                 for k, (tr, te) in enumerate(StratifiedKFold(n_splits, shuffle=True, random_state=a.seed).split(X, y))]
        t0 = time.perf_counter()
        rows = [r for part in Parallel(n_jobs=a.jobs)(delayed(run_fold)(*t) for t in tasks) for r in part]
        pd.DataFrame(rows).to_csv(csv, mode="a", header=not csv.exists(), index=False)
        print(f"{len(tasks)} folds in {time.perf_counter() - t0:.0f}s")
    R = pd.read_csv(csv)
    if R.dataset.nunique() >= 2:
        report(R, out)


if __name__ == "__main__":
    main()
