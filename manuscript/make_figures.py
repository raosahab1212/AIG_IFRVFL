"""
Manuscript figures that are redrawn from the merged results (the others are copied from the run artifacts).

    python manuscript/make_figures.py      # -> manuscript/figures/fig_noise.pdf
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent
BLUE, ORANGE, AQUA, VIOLET, MUTED, INK, INK2, GRID = ("#257de0", "#f47230", "#00b894", "#6a4ce2", "#b3b3b3",
                                                      "#191919", "#666666", "#e6e6e6")
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                     "font.family": "DejaVu Sans"})

M = pd.read_csv(ROOT / "data" / "all_noise" / "means_by_condition.csv")
clean = M[M.scheme == "clean"].set_index("model").gmean1
KEY = {"CS-LOO-RVFL": BLUE, "AIG-IFRVFL (GIF)": ORANGE, "Balanced RF": AQUA, "SMOTE-SVM": VIOLET}
fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.5), sharey=True)
for ax, scheme, title in zip(axes, ["random", "minority"], ["(a) Random label flips", "(b) Minority-to-majority flips"]):
    sub = M[M.scheme == scheme]
    for m in sorted(M.model.unique(), key=lambda m: m in KEY):
        s = sub[sub.model == m].sort_values("rate")
        x = [0.0] + list(100 * s.rate)
        y = [100 * clean[m]] + list(100 * s.gmean1)
        hl = m in KEY
        ax.plot(x, y, color=KEY.get(m, MUTED), lw=2.0 if hl else 0.9, marker="o" if hl else None, ms=6,
                mec="white", mew=1.0, zorder=4 if hl else 2, label=m if hl and scheme == "random" else None)
    ax.set_title(title, fontsize=9, color=INK)
    ax.set_xticks([0, 5, 10, 20]); ax.set_xlabel("flipped training labels (%)")
axes[0].set_ylabel("mean G-mean over 49 datasets (%)")
axes[0].plot([], [], color=MUTED, lw=0.9, label="other models (11)")
fig.legend(loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(ROOT / "figures" / "fig_noise.pdf", bbox_inches="tight")
print("figure: fig_noise")

# --- per-dataset gain over the competitor with the best average G-mean rank (balanced random forest)
import sys  # noqa: E402
import numpy as np  # noqa: E402
sys.path.insert(0, str(ROOT.parent))
from experiment_utils import dataset_means  # noqa: E402

res = pd.read_csv(ROOT / "data" / "all_main" / "main_results.csv.gz")
res = res[res.error.fillna("") == ""]
info = pd.read_csv(ROOT / "data" / "all_main" / "datasets.csv").set_index("dataset")
REF = "Balanced RF"
S = dataset_means(res, "gmean1", ["CS-LOO-RVFL", REF])
d = 100 * (S["CS-LOO-RVFL"] - S[REF])
ir = info.loc[d.index, "IR"]
fig, ax = plt.subplots(figsize=(6.4, 3.4))
pos, neg = d > 1e-9, d < -1e-9
ax.scatter(ir[pos], d[pos], s=38, color=BLUE, edgecolor="white", linewidth=1.0, zorder=3,
           label=f"CS-LOO-RVFL better ({int(pos.sum())})")
ax.scatter(ir[neg], d[neg], s=38, color=ORANGE, edgecolor="white", linewidth=1.0, zorder=3,
           label=f"balanced random forest better ({int(neg.sum())})")
ax.axhline(0, color=INK2, lw=0.9)
ax.set_xscale("log"); ax.set_xlabel("imbalance ratio (log scale)")
ax.set_ylabel("G-mean difference (points)")
ax.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(ROOT / "figures" / "fig_ir.pdf", bbox_inches="tight")
print("figure: fig_ir", int(pos.sum()), int(neg.sum()))

# --- shared display names
def display(m):
    names = {"CS-LOO - ensemble": "CS-LOO w/o ensemble", "CS-LOO - LOO selection": "CS-LOO w/o LOO selection",
             "CS-LOO - threshold": "CS-LOO w/o threshold", "CS-LOO - cost selection": "CS-LOO, alpha = 1 fixed",
             "CS-LOO - class cost": "CS-LOO, alpha = 0", "AIG-IFRVFL (GIF)": "AIG-IFRVFL",
             "SMOTE-SVM": "SMOTE + RBF-SVM", "SMOTE-LightGBM": "SMOTE + LightGBM", "SVM-RBF (balanced)": "RBF-SVM (bal.)"}
    return names.get(m, m.replace(" (balanced)", " (bal.)"))


def is_ablation(m):
    return m.startswith("CS-LOO ") or m.startswith("CS-LOO -") or m.startswith("CS-LOO +")


# --- accuracy-cost trade-off (main study)
G = 100 * dataset_means(res, "gmean1", sorted(res.model.unique())).mean()
T = res.groupby("model")[["fit_time", "tune_time"]].mean().sum(axis=1)
fig, ax = plt.subplots(figsize=(6.6, 4.0))
for m in G.index:
    c, sz, z = (BLUE, 70, 4) if m == "CS-LOO-RVFL" else ((AQUA, 30, 3) if is_ablation(m) else (MUTED, 30, 2))
    ax.scatter(T[m], G[m], s=sz, color=c, edgecolor="white", linewidth=1.0, zorder=z)
labels = {"CS-LOO-RVFL": (8, 6), "Balanced RF": (6, -26), "CatBoost (balanced)": (8, 8), "EasyEnsemble": (-40, -18),
          "CW-RVFL": (-6, 9), "GE-IFRVFL-CIL": (8, -4), "GB-RVFL": (8, -4), "CS-LOO + granular IF": (-110, 10)}
for m, off in labels.items():
    ax.annotate(display(m), (T[m], G[m]), xytext=off, textcoords="offset points", fontsize=7.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
ax.set_xscale("log"); ax.set_xlabel("mean training + tuning time per outer fold (s, log scale)")
ax.set_ylabel("mean G-mean over 49 datasets (%)")
ax.scatter([], [], s=70, color=BLUE, label="CS-LOO-RVFL"); ax.scatter([], [], s=30, color=AQUA, label="ablations")
ax.scatter([], [], s=30, color=MUTED, label="competitors"); ax.legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(ROOT / "figures" / "fig_time.pdf", bbox_inches="tight")
print("figure: fig_time")

# --- LOO study: ensemble size and selection cost
L = pd.read_csv(ROOT / "data" / "loo_study" / "loo_study.csv")
D = L.groupby(["dataset", "method"])[["gmean1", "roc_auc_minority", "select_time"]].mean().reset_index()
E = D[D.method.str.startswith("ensemble")].copy()
E["n"] = E.method.str.extract(r"n=(\d+)").astype(int)
ES = E.groupby("n")[["gmean1", "roc_auc_minority"]].mean() * 100
TS = D[D.method.isin(["LOO selection", "3-fold CV selection", "10-fold CV selection"])].groupby("method").select_time.mean()
fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.0))
for ax, col, lbl, c in [(axes[0], "gmean1", "G-mean (%)", BLUE), (axes[1], "roc_auc_minority", "ROC-AUC (%)", ORANGE)]:
    ax.plot(ES.index, ES[col], "o-", color=c, ms=5, mec="white", mew=1.0)
    ax.set_xscale("log"); ax.set_xticks(list(ES.index)); ax.set_xticklabels([str(n) for n in ES.index])
    ax.set_xlabel("networks averaged"); ax.set_ylabel(lbl)
axes[0].set_title("(a) G-mean vs. ensemble size", fontsize=9, color=INK)
axes[1].set_title("(b) ROC-AUC vs. ensemble size", fontsize=9, color=INK)
order = ["LOO selection", "3-fold CV selection", "10-fold CV selection"]
vals = [TS[o] for o in order]
bars = axes[2].bar(["LOO", "3-fold CV", "10-fold CV"], vals, color=[BLUE, MUTED, INK2], width=0.6)
for b, v in zip(bars, vals):
    axes[2].text(b.get_x() + b.get_width() / 2, v, f"{v:.2f} s", ha="center", va="bottom", fontsize=7.5, color=INK)
axes[2].set_ylabel("selection time per fold (s)"); axes[2].set_title("(c) selection cost", fontsize=9, color=INK)
axes[2].grid(axis="x", visible=False)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "fig_loo_study.pdf", bbox_inches="tight")
print("figure: fig_loo_study")

# --- applications: the RVFL family, with the best of all compared models as reference (keyfacts.json, make_tables.py)
import json  # noqa: E402

FACTS = json.loads((ROOT / "tables" / "keyfacts.json").read_text())["apps"]
FAMILY = ["CS-LOO-RVFL", "AIG-IFRVFL (GIF)", "CW-RVFL", "RVFL", "GE-IFRVFL-CIL", "GB-RVFL", "IF-RVFL"]
H = pd.read_csv(ROOT / "data" / "application_proposed" / "main_results.csv.gz")
T = pd.read_csv(ROOT / "data" / "case_study" / "main_results.csv.gz")
O = pd.read_csv(ROOT / "data" / "oil_spill" / "main_results.csv.gz")
panels = [("Heart failure", H[H.error.fillna("") == ""], "Heart failure (10-fold CV)"),
          ("TYLCV (test set)", T[(T.error.fillna("") == "") & (T.part == "test")], "TYLCV (test set, 5 seeds)"),
          ("Oil spill", O[O.error.fillna("") == ""], "Oil spill (5×10-fold CV)")]
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=True)
for ax, (title, R, unit) in zip(axes, panels):
    g = 100 * R[R.model.isin(FAMILY)].groupby("model").gmean1.agg(["mean", "std"])
    for yi, m in enumerate(FAMILY[::-1]):
        c = BLUE if m == "CS-LOO-RVFL" else MUTED
        ax.plot([g.loc[m, "mean"] - g.loc[m, "std"], g.loc[m, "mean"] + g.loc[m, "std"]], [yi, yi], color=c, lw=2,
                solid_capstyle="round")
        ax.plot(g.loc[m, "mean"], yi, "o", ms=7 if m == "CS-LOO-RVFL" else 5, color=c, mec="white", mew=1.0, zorder=3)
    b = FACTS[title]
    ax.axvline(b["best_gmean_value"], color=ORANGE, lw=1.2, ls="--", zorder=1)
    ax.text(b["best_gmean_value"] - 0.6, len(FAMILY) - 0.45, f"best of all {b['n']}: {display(b['best_gmean'])}",
            color=ORANGE, fontsize=7, ha="right", va="center")
    ax.set_ylim(-0.6, len(FAMILY) - 0.1)
    ax.set_title(unit, fontsize=9)
    ax.set_xlabel("G-mean (%)")
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(FAMILY))); axes[0].set_yticklabels([display(m) for m in FAMILY[::-1]], fontsize=8)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "fig_apps.pdf", bbox_inches="tight")
print("figure: fig_apps")
