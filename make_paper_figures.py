"""
Figures of the CS-LOO-RVFL paper from a merged results folder.

    python make_paper_figures.py [results dir]          # default "results"; figures -> <results>/figures/

fig_cd_gmean, fig_cd_rocauc   Nemenyi critical-difference diagrams (main study)
fig_wtl                        wins / ties / losses of CS-LOO-RVFL against every competitor (G-mean, ROC-AUC)
fig_ablation                   effect of removing each ingredient (mean paired difference, 95% bootstrap CI)
fig_ir                         per-dataset gain over the strongest competitor against the imbalance ratio
fig_time                       accuracy-cost trade-off: mean G-mean vs training + tuning time
fig_noise                      G-mean under random and minority-only label noise
Each figure is written as PNG (300 dpi) and PDF.  Palette: validated reference categorical palette (slot 1 blue
= proposed model; other slots in fixed order); text in neutral inks; recessive grid.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experiment_utils import average_ranks, dataset_means, nemenyi_cd, wilcoxon_vs  # noqa: E402
from run_experiments import ABLATION_MEANING, PROPOSED, PROPOSED_MODELS, cd_diagram  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#257de0", "#f47230", "#00b894", "#f2a600",
                                                          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "font.family": "DejaVu Sans"})


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("figure:", out / f"{name}.png")


def load(path):
    r = pd.read_csv(path)
    r["error"] = r["error"].fillna("")
    return r[r.error == ""]


def competitors(models):
    return [m for m in models if m not in PROPOSED_MODELS]


def fig_cd(ok, models, out):
    for metric, label, name in [("gmean1", "G-mean", "fig_cd_gmean"), ("roc_auc_minority", "ROC-AUC", "fig_cd_rocauc")]:
        S = dataset_means(ok, metric, models)
        cd_diagram(average_ranks(S), nemenyi_cd(S.shape[1], S.shape[0]),
                   f"Nemenyi critical difference, {label} ({S.shape[0]} datasets, alpha = 0.05)",
                   out / f"{name}.png", PROPOSED)
        print("figure:", out / f"{name}.png")


def fig_wtl(ok, models, out):
    comp = competitors(models)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 0.28 * len(comp) + 1.4), sharey=True)
    order = None
    for ax, (metric, label) in zip(axes, [("gmean1", "G-mean"), ("roc_auc_minority", "ROC-AUC")]):
        W = wilcoxon_vs(dataset_means(ok, metric, [PROPOSED] + comp), PROPOSED).set_index("competitor")
        if order is None:
            order = W.sort_values(["wins"]).index.tolist()
        W = W.loc[order]
        y = np.arange(len(order))
        n = W.wins + W.ties + W.losses
        ax.barh(y, W.wins, color=BLUE, height=0.7, edgecolor="white", linewidth=1, label="wins")
        ax.barh(y, W.ties, left=W.wins, color=MUTED, height=0.7, edgecolor="white", linewidth=1, label="ties")
        ax.barh(y, W.losses, left=W.wins + W.ties, color=ORANGE, height=0.7, edgecolor="white", linewidth=1,
                label="losses")
        ax.axvline(n.max() / 2, color=INK2, lw=0.8, ls=(0, (3, 3)))
        for yi, m in zip(y, order):
            sig = W.loc[m, "p_holm"] < 0.05
            ax.text(n.max() + 0.6, yi, ("*" if sig else "") + f"{int(W.loc[m, 'wins'])}/{int(W.loc[m, 'ties'])}/"
                    f"{int(W.loc[m, 'losses'])}", va="center", fontsize=7.5, color=INK)
        ax.set_yticks(y); ax.set_yticklabels(order, fontsize=8)
        ax.set_xlim(0, n.max() * 1.22); ax.grid(axis="y", visible=False)
        ax.set_xlabel("datasets"); ax.set_title(f"{label}: {PROPOSED} vs competitor", fontsize=9, color=INK)
    axes[0].legend(loc="lower right", fontsize=8, ncol=3, bbox_to_anchor=(1.0, -0.02 - 3.0 / (len(comp) + 4)))
    fig.text(0.01, -0.01, "* significant after Holm correction (Wilcoxon, alpha = 0.05); dashed line = half of the datasets",
             fontsize=7.5, color=INK2)
    fig.tight_layout()
    save(fig, out, "fig_wtl")


def bootstrap_ci(d, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = d.values[idx].mean(axis=1)
    return np.percentile(m, [2.5, 97.5])


def fig_ablation(ok, models, out):
    abl = [m for m in models if m in PROPOSED_MODELS and m != PROPOSED]
    if not abl:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 0.45 * len(abl) + 1.3), sharey=True)
    for ax, (metric, label) in zip(axes, [("gmean1", "G-mean"), ("roc_auc_minority", "ROC-AUC")]):
        S = dataset_means(ok, metric, [PROPOSED] + abl)
        W = wilcoxon_vs(S, PROPOSED).set_index("competitor")
        for i, m in enumerate(abl):
            d = 100 * (S[PROPOSED] - S[m])
            lo, hi = bootstrap_ci(d)
            sig = W.loc[m, "p_holm"] < 0.05
            ax.plot([lo, hi], [i, i], color=BLUE if sig else MUTED, lw=2, solid_capstyle="round")
            ax.plot(d.mean(), i, "o", ms=8, color=BLUE if sig else "white", mec=BLUE if sig else INK2, mew=1.5)
        ax.axvline(0, color=INK2, lw=0.9)
        ax.set_yticks(range(len(abl)))
        import textwrap
        ax.set_yticklabels([m + "\n" + textwrap.fill(ABLATION_MEANING.get(m, ""), 42) for m in abl], fontsize=7)
        ax.invert_yaxis(); ax.grid(axis="y", visible=False)
        ax.set_xlabel("difference (percentage points)")
        ax.set_title(f"{label}: {PROPOSED} minus ablation", fontsize=9, color=INK)
    fig.text(0.01, 1.0, "positive = the removed ingredient helps", fontsize=8, color=INK2)
    fig.text(0.01, -0.02, "Dots: mean over datasets; bars: 95% bootstrap CI; filled = significant after Holm "
             "correction (Wilcoxon, alpha = 0.05)", fontsize=7.5, color=INK2)
    fig.tight_layout()
    save(fig, out, "fig_ablation")


def fig_ir(ok, models, info, out):
    comp = competitors(models)
    S = dataset_means(ok, "gmean1", [PROPOSED] + comp)
    best = S[comp].mean().idxmax()                       # strongest competitor on average
    d = 100 * (S[PROPOSED] - S[best])
    ir = info.set_index("dataset").loc[d.index, "IR"]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    pos, neg = d > 1e-9, d < -1e-9
    ax.scatter(ir[pos], d[pos], s=42, color=BLUE, edgecolor="white", linewidth=1.2, label=f"{PROPOSED} better", zorder=3)
    ax.scatter(ir[neg], d[neg], s=42, color=ORANGE, edgecolor="white", linewidth=1.2, label=f"{best} better", zorder=3)
    if (~pos & ~neg).any():
        ax.scatter(ir[~pos & ~neg], d[~pos & ~neg], s=42, color=MUTED, edgecolor="white", linewidth=1.2, label="tie", zorder=3)
    ax.axhline(0, color=INK2, lw=0.9)
    ax.set_xscale("log"); ax.set_xlabel("imbalance ratio (log scale)")
    ax.set_ylabel(f"G-mean difference vs {best} (pp)")
    ax.set_title(f"Per-dataset gain over the strongest competitor ({len(d)} datasets; "
                 f"{int(pos.sum())} wins, {int(neg.sum())} losses)", fontsize=9, color=INK)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    save(fig, out, "fig_ir")


def fig_time(ok, models, out):
    G = 100 * dataset_means(ok, "gmean1", models).mean()
    T = ok.groupby("model")[["fit_time", "tune_time"]].mean().sum(axis=1).loc[models]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for m in models:
        c, s, z = (BLUE, 70, 4) if m == PROPOSED else ((AQUA, 34, 3) if m in PROPOSED_MODELS else (MUTED, 34, 2))
        ax.scatter(T[m], G[m], s=s, color=c, edgecolor="white", linewidth=1.2, zorder=z)
    top = [PROPOSED] + G[competitors(models)].sort_values(ascending=False).index[:3].tolist()
    offsets = [(6, 6), (6, -12), (6, -24), (6, 14)]
    for m, off in zip(top, offsets):
        ax.annotate(m, (T[m], G[m]), xytext=off, textcoords="offset points", fontsize=7.5, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_xscale("log"); ax.set_xlabel("mean training + tuning time per outer fold (s, log scale)")
    ax.set_ylabel("mean G-mean over datasets (%)")
    ax.scatter([], [], s=70, color=BLUE, label=PROPOSED); ax.scatter([], [], s=34, color=AQUA, label="ablations")
    ax.scatter([], [], s=34, color=MUTED, label="competitors")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Accuracy-cost trade-off", fontsize=9, color=INK)
    fig.tight_layout()
    save(fig, out, "fig_time")


def fig_noise(nz, out):
    models = list(nz.model.unique())
    key = [PROPOSED] + [m for m in ["CS-LOO + granular IF", "CatBoost (balanced)", "Balanced RF", "SMOTE-SVM",
                                    "GE-IFRVFL-CIL"] if m in models][:3]
    colors = dict(zip(key, [BLUE, ORANGE, AQUA, VIOLET]))
    M = (nz.groupby(["scheme", "rate", "dataset", "model"]).gmean1.mean().groupby(["scheme", "rate", "model"]).mean()
         .reset_index())
    clean = M[M.scheme == "clean"].set_index("model").gmean1
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for ax, scheme in zip(axes, ["random", "minority"]):
        sub = M[M.scheme == scheme]
        for m in models:
            s = sub[sub.model == m].sort_values("rate")
            x = np.r_[0.0, s.rate.values]; yv = 100 * np.r_[clean.get(m, np.nan), s.gmean1.values]
            hl = m in colors
            ax.plot(100 * x, yv, color=colors.get(m, MUTED), lw=2 if hl else 1, marker="o" if hl else None, ms=8 if hl else 0,
                    mec="white", mew=1.2, zorder=4 if hl else 2, label=m if hl else None)
            if hl:
                ax.annotate(m, (100 * x[-1], yv[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7.5,
                            color=INK, va="center")
        ax.set_xlabel("flipped training labels (%)")
        ax.set_title(f"{'Random' if scheme == 'random' else 'Minority-only'} label noise", fontsize=9, color=INK)
        ax.set_xticks([0, 5, 10, 20])
    axes[0].set_ylabel("mean G-mean over datasets (%)")
    axes[1].plot([], [], color=MUTED, lw=1, label="other models")
    axes[1].legend(fontsize=7.5, loc="lower left")
    fig.tight_layout()
    save(fig, out, "fig_noise")


def fig_case_study(cs, out):
    """TYLCV case study: independent test set, mean +- SD over 5 seeds (G-mean and MCC), models ordered by G-mean."""
    T = cs[cs.part == "test"]
    if T.empty:
        return
    g = T.groupby("model")[["gmean1", "mcc"]]
    M, S = 100 * g.mean(), 100 * g.std().fillna(0)
    order = M.gmean1.sort_values().index.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 0.27 * len(order) + 1.4), sharey=True)
    for ax, metric, label in zip(axes, ["gmean1", "mcc"], ["G-mean (%)", "MCC (x100)"]):
        y = np.arange(len(order))
        for yi, m in zip(y, order):
            hl = m == PROPOSED
            c = BLUE if hl else (AQUA if m in PROPOSED_MODELS else MUTED)
            ax.plot([M.loc[m, metric] - S.loc[m, metric], M.loc[m, metric] + S.loc[m, metric]], [yi, yi], color=c, lw=2,
                    solid_capstyle="round")
            ax.plot(M.loc[m, metric], yi, "o", ms=8 if hl else 6, color=c, mec="white", mew=1.2, zorder=3)
        ax.set_yticks(y); ax.set_yticklabels(order, fontsize=7.5); ax.grid(axis="y", visible=False)
        ax.set_xlabel(label)
    axes[0].set_title("TYLCV virulence, independent test set (474 ORFs, 35 mild)", fontsize=9, color=INK, loc="left")
    axes[1].plot([], [], "o", color=BLUE, label=PROPOSED); axes[1].plot([], [], "o", color=AQUA, label="ablations")
    axes[1].plot([], [], "o", color=MUTED, label="competitors"); axes[1].legend(fontsize=7.5, loc="lower right")
    fig.text(0.01, -0.01, "Dots: mean over 5 seeds; bars: +- 1 SD. Same models, tuning and metrics as the benchmark study.",
             fontsize=7.5, color=INK2)
    fig.tight_layout()
    save(fig, out, "fig_case_study")


def main(root="results"):
    root = Path(root)
    out = root / "figures"; out.mkdir(parents=True, exist_ok=True)
    main_csv = root / "all_main" / "main_results.csv"
    if main_csv.exists():
        ok = load(main_csv)
        models = [PROPOSED] + [m for m in ok.model.unique() if m != PROPOSED]
        for f in (fig_cd, fig_wtl, fig_ablation, fig_time):
            try:
                f(ok, models, out)
            except Exception as exc:
                print(f"{f.__name__} skipped: {type(exc).__name__}: {exc}")
        info_csv = root / "all_main" / "datasets.csv"
        if info_csv.exists():
            try:
                fig_ir(ok, models, pd.read_csv(info_csv), out)
            except Exception as exc:
                print(f"fig_ir skipped: {type(exc).__name__}: {exc}")
    cs_csv = root / "case_study" / "main_results.csv"
    if cs_csv.exists():
        try:
            fig_case_study(load(cs_csv), out)
        except Exception as exc:
            print(f"fig_case_study skipped: {type(exc).__name__}: {exc}")
    noise_csv = root / "all_noise" / "main_results.csv"
    if noise_csv.exists():
        try:
            fig_noise(load(noise_csv), out)
        except Exception as exc:
            print(f"fig_noise skipped: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
