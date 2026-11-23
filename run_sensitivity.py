"""
Parameter studies of AIG-IFRVFL, 10-fold CV with min-max normalised features.

    python run_sensitivity.py                 # ball-parameter sensitivity on every dataset + parameter-effect grids
    python run_sensitivity.py --variant "AIG-IFRVFL (GIF)" --out results/sensitivity_proposed   # proposed model,
                                              # also temperature, q_rung and trust_iterations

1. One-at-a-time sensitivity to the granular-ball construction parameters (all other parameters at the defaults
   of the "AIG-IFRVFL (tuned)" variant) on every dataset.
2. Parameter effect: AUC over the grid regularisation lam x hidden units on three datasets of increasing
   imbalance ratio.

Outputs (results/sensitivity/): sensitivity.csv, summary.csv, fig_sensitivity.png/pdf, surface.csv,
fig_parameter_effect.png/pdf, REPORT.md.
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import friedmanchisquare
from sklearn.model_selection import StratifiedKFold

from aig_ifrvfl import make_variant
from experiment_utils import evaluate, load_keel_dir
from run_experiments import with_imputer

GRID = {
    "n_min": [3, 5, 10, 20],
    "tau0": [0.5, 0.6, 0.7, 0.8],
    "kappa": [0.0, 0.1, 0.3, 0.5],
    "n_max": [None, 20, 50, 100],
    "tau_max": [0.9, 0.95, 1.0],
}
DEFAULT = {"n_min": 10, "tau0": 0.6, "kappa": 0.3, "n_max": None, "tau_max": 0.95}
# extra parameters of the proposed granular IF layer (variant "AIG-IFRVFL (GIF)")
GRID_GIF = {"temperature": [0.1, 0.25, 0.5, 1.0], "q_rung": [1.0, 2.0, 3.0], "trust_iterations": [1, 2, 3, 5]}
DEFAULT_GIF = {"temperature": 0.25, "q_rung": 1.0, "trust_iterations": 3}
SURFACE_DATASETS = ["yeast1", "ecoli4", "yeast4"]
SURFACE_LAM = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3]
SURFACE_H = [25, 50, 100, 200, 400]


def fit_eval(X, y, tr, te, seed, variant="AIG-IFRVFL (tuned)", **params):
    cls, cnt = np.unique(y[tr], return_counts=True)
    m = with_imputer(make_variant(variant, random_state=seed, standardize=False, **params))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(X[tr], y[tr])
    r = evaluate(m, X[te], y[te], cls[np.argmin(cnt)])
    return r, m[-1].n_balls_


def task(ds, X, y, param, value, fold, tr, te, seed, variant="AIG-IFRVFL (tuned)"):
    r, nb = fit_eval(X, y, tr, te, seed, variant, **{param: value})
    return dict(dataset=ds, param=param, value=str(value), fold=fold, n_balls=nb,
                auc=r["auc"], gmean1=r["gmean1"], accuracy=r["accuracy"])


def surface_task(ds, X, y, lam, h, fold, tr, te, seed, variant="AIG-IFRVFL (tuned)"):
    r, _ = fit_eval(X, y, tr, te, seed, variant, lam=lam, hidden_units=h)
    return dict(dataset=ds, lam=lam, hidden_units=h, fold=fold, auc=r["auc"], accuracy=r["accuracy"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path(__file__).resolve().parent / "data"))
    ap.add_argument("--out", default="results/sensitivity")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--variant", default="AIG-IFRVFL (tuned)", help='e.g. "AIG-IFRVFL (GIF)" for the proposed model')
    ap.add_argument("--mode", choices=["full", "quick"], default="full", help="quick: 4 datasets, 3 folds")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    global GRID, DEFAULT
    if a.variant == "AIG-IFRVFL (GIF)":
        GRID, DEFAULT = {**GRID, **GRID_GIF}, {**DEFAULT, **DEFAULT_GIF}
    datasets = {k: (X, np.unique(y, return_inverse=True)[1]) for k, (X, y) in load_keel_dir(a.data).items()}
    n_splits = 10
    if a.mode == "quick":
        keep = [d for d in SURFACE_DATASETS if d in datasets] + [d for d in datasets if d not in SURFACE_DATASETS][:1]
        datasets, n_splits = {k: datasets[k] for k in keep}, 3
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=a.seed)

    # 1. ball-parameter sensitivity
    jobs = [(ds, X, y, p, v, k, tr, te, a.seed + k, a.variant) for ds, (X, y) in datasets.items()
            for k, (tr, te) in enumerate(cv.split(X, y)) for p, vals in GRID.items() for v in vals]
    t0 = time.perf_counter()
    R = pd.DataFrame(Parallel(n_jobs=a.jobs)(delayed(task)(*j) for j in jobs))
    R.to_csv(out / "sensitivity.csv", index=False)
    print(f"{len(jobs)} sensitivity fits in {time.perf_counter() - t0:.0f}s")
    D = R.groupby(["param", "value", "dataset"])[["auc", "gmean1", "n_balls"]].mean().reset_index()
    rows = []
    for p, vals in GRID.items():
        P = D[D.param == p].pivot(index="dataset", columns="value", values="auc")[[str(v) for v in vals]]
        ranks = P.rank(axis=1, ascending=False).mean()
        varying = P.nunique(axis=1).max() > 1
        pval = friedmanchisquare(*[P[c] for c in P.columns]).pvalue if varying else np.nan
        for v in vals:
            sub = D[(D.param == p) & (D.value == str(v))]
            rows.append(dict(param=p, value=str(v), default=v == DEFAULT[p], auc=sub.auc.mean(),
                             gmean1=sub.gmean1.mean(), n_balls=sub.n_balls.mean(), mean_rank=ranks[str(v)],
                             friedman_p=pval))
    S = pd.DataFrame(rows); S.to_csv(out / "summary.csv", index=False)

    # 2. parameter effect (lam x hidden units)
    jobs = [(ds, *datasets[ds], lam, h, k, tr, te, a.seed + k, a.variant) for ds in SURFACE_DATASETS if ds in datasets
            for k, (tr, te) in enumerate(cv.split(*datasets[ds])) for lam in SURFACE_LAM for h in SURFACE_H]
    t0 = time.perf_counter()
    SF = pd.DataFrame(Parallel(n_jobs=a.jobs)(delayed(surface_task)(*j) for j in jobs))
    SF.to_csv(out / "surface.csv", index=False)
    print(f"{len(jobs)} parameter-effect fits in {time.perf_counter() - t0:.0f}s")
    SFm = SF.groupby(["dataset", "lam", "hidden_units"]).auc.mean().reset_index()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(GRID), figsize=(3.0 * len(GRID), 2.8), sharey=True)
    for ax, (p, vals) in zip(axes, GRID.items()):
        sub = S[S.param == p]
        x = np.arange(len(vals))
        ax.plot(x, sub.auc, marker="o", color="#2a78d6", lw=2)
        ax.scatter([i for i, v in enumerate(vals) if v == DEFAULT[p]], sub[sub.default].auc, s=90,
                   facecolor="none", edgecolor="#eb6834", lw=1.5, zorder=4)
        ax.set_xticks(x); ax.set_xticklabels([str(v) for v in vals]); ax.set_title(p, fontsize=9); ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean AUC over datasets")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_sensitivity.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    names = [d for d in SURFACE_DATASETS if d in set(SFm.dataset)]
    fig, axes = plt.subplots(1, len(names), figsize=(3.8 * len(names), 3.2))
    for ax, ds in zip(np.atleast_1d(axes), names):
        G = SFm[SFm.dataset == ds].pivot(index="hidden_units", columns="lam", values="auc").loc[SURFACE_H, SURFACE_LAM]
        im = ax.imshow(G.values, cmap="Blues", aspect="auto", origin="lower")
        ax.set_xticks(range(len(SURFACE_LAM))); ax.set_xticklabels([f"{v:g}" for v in SURFACE_LAM], fontsize=7)
        ax.set_yticks(range(len(SURFACE_H))); ax.set_yticklabels(SURFACE_H, fontsize=7)
        ax.set_xlabel(r"regularisation $\lambda$"); ax.set_ylabel("hidden units")
        for i in range(G.shape[0]):
            for j in range(G.shape[1]):
                v = G.values[i, j]
                ax.text(j, i, f"{100 * v:.1f}", ha="center", va="center", fontsize=6,
                        color="white" if v > np.nanmean(G.values) else "#0b0b0b")
        ax.set_title(ds, fontsize=9)
        fig.colorbar(im, ax=ax, shrink=0.8, label="AUC")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_parameter_effect.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    lines = [f"# Parameter studies of {a.variant} ({len(datasets)} datasets, {n_splits}-fold CV)\n", f"Defaults: {DEFAULT}\n",
             S.round(4).to_markdown(index=False),
             "\nAUC range over the values of each parameter:\n",
             S.groupby("param").auc.agg(lambda s: s.max() - s.min()).round(4).to_markdown(),
             "\n## Parameter effect (mean AUC, lam x hidden units)\n"]
    for ds in names:
        G = SFm[SFm.dataset == ds].pivot(index="hidden_units", columns="lam", values="auc")
        lines += [f"\n### {ds}\n", G.round(4).to_markdown()]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(S.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
