"""
Figures from the results folders (10-fold CV protocol).

    python make_figures.py                       # reads results/main, writes results/main/figures

fig_radar_family / fig_radar_ml   per-dataset accuracy (a) and AUC (b), AIG-IFRVFL vs each model group
fig_cd_family / fig_cd_ml         Nemenyi critical-difference plots of accuracy (a) and AUC (b)
fig_time                          training time per dataset (RVFL family)
fig_ablation                      component contributions (full model minus ablation)
fig_illustration                  2-D toy example: raw vs balanced granulation, sample weights, decision boundaries
summary.json                      numbers used by paper/make_paper_tables.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiment_utils import average_ranks, dataset_means, nemenyi_cd, wilcoxon_vs

REF = "AIG-IFRVFL (tuned)"
FAMILY = ["RVFL", "CW-RVFL", "GB-RVFL", "IF-RVFL", "GE-IFRVFL-CIL", REF]
ML = ["SVM-RBF", "LR", "RF", "Extra Trees", "AdaBoost", "XGBoost", "LightGBM", "CatBoost", REF]
SHORT = {REF: "AIG-IFRVFL", "SVM-RBF": "SVM", "Extra Trees": "ET",
         "AIG tuned - samples": "AIG (centres)", "AIG tuned - IF": "AIG (β=γ=0)",
         "AIG tuned - reliability": "AIG (β=0)", "AIG tuned - consistency": "AIG (γ=0)",
         "AIG tuned - bias": "AIG (no bias)", "AIG tuned + threshold": "AIG (+LOO thr.)",
         "AIG-IFRVFL (LOO)": "AIG-IFRVFL (LOO-IF)", "AIG LOO - hesitation": "AIG (LOO, no hesitation)",
         "AIG-IFRVFL (GIF)": "AIG-IFRVFL (GIF)", "AIG GIF - hesitation": "AIG (GIF, no hesitation)",
         "AIG GIF - iteration": "AIG (GIF, one pass)", "AIG GIF + refurbishment": "AIG (GIF + refurbishment)",
         "AIG GIF q=2 (Pythagorean)": "AIG (GIF, q=2)", "AIG GIF q=3 (Fermatean)": "AIG (GIF, q=3)"}
ABLATIONS = [("AIG tuned - samples", "Train on samples"),
             ("AIG tuned - IF", "IF weighting (beta and gamma)"),
             ("AIG tuned - reliability", "IF reliability Q (beta)"),
             ("AIG tuned - consistency", "Label consistency (gamma)"),
             ("AIG tuned - bias", "Output bias"),
             ("AIG tuned + threshold", "LOO G-mean threshold")]
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"
GRAY, INK, MUTED = "#b4b2a9", "#0b0b0b", "#898781"
PALETTE = ["#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948", "#7a6c5d", "#11a3b8"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e1e0d9", "axes.axisbelow": True, "savefig.bbox": "tight"})


def short(m):
    return SHORT.get(m, m)


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=220)
    plt.close(fig)


def radar(ax, M, models, title):
    ds = list(M.index)
    ang = np.linspace(0, 2 * np.pi, len(ds), endpoint=False).tolist(); ang += ang[:1]
    others = [m for m in models if m != REF]
    for i, m in enumerate(others + [REF]):
        v = list(100 * M[m].values); v += v[:1]
        ax.plot(ang, v, lw=2.4 if m == REF else 1.0, color=BLUE if m == REF else PALETTE[i % len(PALETTE)],
                label=short(m), zorder=5 if m == REF else 2)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels(ds, fontsize=5.2)
    ax.tick_params(axis="y", labelsize=6); ax.set_title(title, fontsize=9, pad=14)


def cd_plot(ax, avg_rank, cd, title):
    avg_rank = avg_rank.sort_values(); k = len(avg_rank); r = avg_rank.values
    names = [short(n) for n in avg_rank.index]; half = (k + 1) // 2
    ax.set_xlim(0.3, k + 0.7); ax.set_ylim(-(half + 0.8), 2.0); ax.axis("off")
    ax.plot([1, k], [0, 0], color="#52514e", lw=0.9)
    for t in range(1, k + 1):
        ax.plot([t, t], [0, 0.15], color="#52514e", lw=0.9); ax.text(t, 0.28, str(t), ha="center", fontsize=7)
    for i, (nm, rk) in enumerate(zip(names, r)):
        left = i < half
        y = -(i + 1.0) if left else -(k - i)
        x_end = 0.6 if left else k + 0.4
        ax.plot([rk, rk, x_end], [0, y, y], color="#0b0b0b", lw=0.7)
        ax.text(x_end + (-0.06 if left else 0.06), y, f"{nm} ({rk:.2f})", ha="right" if left else "left",
                va="center", fontsize=7, fontweight="bold" if nm == short(REF) else "normal")
    groups = []
    for i in range(k):
        j = i
        while j + 1 < k and r[j + 1] - r[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in groups):
            groups.append((i, j))
    for g, (i, j) in enumerate(groups):
        ax.plot([r[i] - 0.04, r[j] + 0.04], [-0.3 - 0.2 * g] * 2, color="#4a3aa7", lw=2.4, solid_capstyle="round")
    ax.plot([1, 1 + cd], [1.4, 1.4], color="#e34948", lw=1.8)
    ax.text(1 + cd / 2, 1.55, f"CD = {cd:.2f}", ha="center", fontsize=7)
    ax.set_title(title, fontsize=9)


def illustration(out):
    """Toy 2-D example: raw vs balanced purity granulation, sample weights and decision boundaries."""
    from matplotlib.patches import Circle
    from aig_ifrvfl import make_variant
    rng = np.random.default_rng(3)
    maj = rng.normal([0.0, 0.0], 1.0, size=(380, 2))
    mino = np.vstack([rng.normal([2.2, 1.6], 0.45, size=(17, 2)), [[-0.6, 0.2], [0.3, -0.9], [-1.2, -0.5]]])
    X = np.vstack([maj, mino]); y = np.r_[np.zeros(len(maj), int), np.ones(len(mino), int)]
    X = (X - X.min(0)) / (X.max(0) - X.min(0))
    common = dict(random_state=0, standardize=False, lam=10.0, hidden_units=100)
    raw = make_variant("AIG-IFRVFL (tuned)", purity="raw", **common).fit(X, y)
    aig = make_variant("AIG-IFRVFL (tuned)", n_max=40, **common).fit(X, y)
    rvfl = make_variant("RVFL", **common).fit(X, y)
    gx, gy = np.meshgrid(np.linspace(-0.02, 1.02, 300), np.linspace(-0.02, 1.02, 300))
    G = np.c_[gx.ravel(), gy.ravel()]

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9))
    for ax, model, title in [(axes[0], raw, f"(a) raw purity: {raw.n_balls_} ball"),
                             (axes[1], aig, f"(b) balanced purity: {aig.n_balls_} balls")]:
        for b in model.balls_:
            ax.add_patch(Circle(b.center, b.radius, fill=False, lw=0.9,
                                color=ORANGE if b.dominant == 1 else GRAY, alpha=0.9))
        ax.scatter(*X[y == 0].T, s=6, color="#8f8d86", lw=0)
        ax.scatter(*X[y == 1].T, s=22, color=ORANGE, marker="^", lw=0)
        ax.set_title(title, fontsize=9)
    w = aig.w_
    sc = axes[2].scatter(*X.T, c=np.log10(w), s=8 + 30 * (y == 1), cmap="viridis", marker="o", lw=0)
    for model, col, ls, lab in [(rvfl, GRAY, "--", "RVFL"), (aig, BLUE, "-", "AIG-IFRVFL")]:
        s = model.decision_function(G)
        s = s if s.ndim == 1 else s[:, 1] - s[:, 0]
        axes[2].contour(gx, gy, s.reshape(gx.shape), levels=[0], colors=col, linestyles=ls, linewidths=1.6)
        axes[2].plot([], [], color=col, ls=ls, label=lab)
    axes[2].legend(frameon=False, fontsize=7.5, loc="lower right")
    axes[2].set_title("(c) sample weights and boundaries", fontsize=9)
    fig.colorbar(sc, ax=axes[2], shrink=0.85, label=r"$\log_{10}\omega_i$")
    for ax in axes:
        ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    save(fig, out, "fig_illustration")


def main(res_dir="results/main"):
    res_dir = Path(res_dir); out = res_dir / "figures"; out.mkdir(exist_ok=True)
    res = pd.read_csv(res_dir / "main_results.csv"); res["error"] = res["error"].fillna("")
    ok = res[res.error == ""]
    info = pd.read_csv(res_dir / "datasets.csv").set_index("dataset")
    order = info.sort_values("IR").index.tolist()
    summary = {}

    for tag, models, title in [("family", FAMILY, "RVFL-family models"), ("ml", ML, "machine-learning algorithms")]:
        models = [m for m in models if m in set(ok.model)]
        fig = plt.figure(figsize=(11.5, 5.4))
        for j, metric in enumerate(["accuracy", "auc"]):
            M = ok.groupby(["dataset", "model"])[metric].mean().unstack().loc[order, models]
            ax = fig.add_subplot(1, 2, j + 1, polar=True)
            radar(ax, M, models, f"({'ab'[j]}) {'Accuracy' if metric == 'accuracy' else 'AUC'} (%)")
        h, l = fig.axes[0].get_legend_handles_labels()
        fig.legend(h, l, ncol=min(len(l), 5), loc="lower center", frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.04))
        save(fig, out, f"fig_radar_{tag}")

        fig, axes = plt.subplots(2, 1, figsize=(7.5, 2 * (0.32 * len(models) + 1.6)))
        for ax, metric in zip(axes, ["accuracy", "auc"]):
            S = dataset_means(ok, metric, models)
            cd_plot(ax, average_ranks(S), nemenyi_cd(S.shape[1], S.shape[0]),
                    f"({'ab'[metric == 'auc']}) {'Accuracy' if metric == 'accuracy' else 'AUC'}")
        save(fig, out, f"fig_cd_{tag}")
        summary[tag] = {m: {"ranks": average_ranks(dataset_means(ok, m, models)).round(3).to_dict()}
                        for m in ["accuracy", "auc", "f_measure", "gmean1", "gmean2"]}

    # training time of the RVFL family (final fit, seconds per fold)
    fam = [m for m in FAMILY if m in set(ok.model)]
    T = ok.groupby(["dataset", "model"]).fit_time.mean().unstack().loc[order, fam]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for i, m in enumerate(fam):
        ax.plot(range(len(order)), T[m].values, lw=2.2 if m == REF else 1.1, marker="o", ms=2.5,
                color=BLUE if m == REF else PALETTE[i], label=short(m))
    ax.set_yscale("log"); ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=70, ha="right", fontsize=6)
    ax.set_ylabel("training time per fold (s, log)"); ax.legend(ncol=6, frameon=False, fontsize=7.5)
    save(fig, out, "fig_time")

    # ablation
    abl = [(a, lab) for a, lab in ABLATIONS if a in set(ok.model)]
    if abl:
        rows = []
        for metric in ["auc", "gmean1", "accuracy"]:
            S = dataset_means(ok, metric, [REF] + [a for a, _ in abl])
            w = wilcoxon_vs(S, REF).set_index("competitor")
            for a, lab in abl:
                sign = -1.0 if a.endswith("+ threshold") else 1.0
                rows.append(dict(ablation=a, component=lab, metric=metric, effect=sign * w.loc[a, "mean_diff"],
                                 mean=S[a].mean(), full=S[REF].mean(), p_holm=w.loc[a, "p_holm"],
                                 wins=int(w.loc[a, "wins"]), losses=int(w.loc[a, "losses"])))
        A = pd.DataFrame(rows)
        fig, ax = plt.subplots(figsize=(7.6, 3.2))
        comps = [lab for _, lab in abl]; x = np.arange(len(comps)); wdt = 0.36
        for k, (metric, c) in enumerate([("auc", BLUE), ("accuracy", ORANGE)]):
            sub = A[A.metric == metric].set_index("component").loc[comps]
            bars = ax.bar(x + (k - 0.5) * wdt, 100 * sub.effect, wdt * 0.92, color=c,
                          label="AUC" if metric == "auc" else "Accuracy")
            for b, p in zip(bars, sub.p_holm):
                if p < 0.05:
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + (0.15 if b.get_height() >= 0 else -0.6), "*",
                            ha="center", fontsize=11)
        ax.axhline(0, color="#c3c2b7", lw=1); ax.set_xticks(x); ax.set_xticklabels(comps, rotation=25, ha="right")
        ax.set_ylabel("contribution (percentage points)"); ax.legend(frameon=False, fontsize=8); ax.grid(axis="x", visible=False)
        save(fig, out, "fig_ablation")
        summary["ablation"] = A.round(5).to_dict("records")

    illustration(out)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    print("figures written to", out.resolve())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/main")
