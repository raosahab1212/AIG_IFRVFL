"""
Real-world application: oil spill detection in satellite radar images, with the protocol of the main study.

    python run_realworld.py --dataset oil_spill --download data_rw                                  # fetch, verify
    python run_realworld.py --dataset oil_spill --data data_rw --repeat 0 --fold 3 --models "..."   # one outer fold
    python run_realworld.py --dataset oil_spill --report-only --out results/realworld_oil_spill     # REPORT.md, figures

Data: 937 radar image patches, 49 features, 41 oil slicks (minority, positive class), IR 21.9; OpenML "oil_spill"
(version 1); Kubat, Holte and Matwin, Machine Learning 30 (1998) 195-215. Checked against these counts after download.

Protocol: the one of the main study, unchanged (run_experiments.tune_and_evaluate): 5 x stratified 10-fold CV
(random_state 2026, task seed 2026 + 1000 * repeat + fold), inner stratified 3-fold randomised search with 20
configurations selected by G-mean, training-fold median imputation and min-max scaling, the same 26 models and search
spaces. Statistics on one dataset: per-fold paired comparisons of CS-LOO-RVFL with every model by the corrected
resampled t-test for repeated k-fold CV (Nadeau and Bengio 2003; Bouckaert and Frank 2004), Holm-corrected within the
19 competitors and within the 6 ablations; folds won / tied / lost and the Wilcoxon test over folds are descriptive
(folds of repeated CV are not independent).
"""
from __future__ import annotations

import argparse
import hashlib
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

from experiment_utils import holm, wilcoxon_vs
from run_experiments import (ABLATION_MODELS, CANDIDATE_MODELS, CONTROL_MODELS, MODES, PROPOSED, PROPOSED_MODELS,
                             RVFL_MODELS, tune_and_evaluate)

DATASETS = {
    "oil_spill": dict(source=("openml_name", "oil_spill"), n=937, d=49, n_min=41, short="Oil spill",
                      title="oil spill detection in satellite radar images", minority="oil slicks",
                      unit="radar image patches"),
}
DS, INFO = None, None


def set_dataset(name):
    global DS, INFO
    DS, INFO = name, DATASETS[name]
METRICS = [("gmean1", "G-mean"), ("auc", "BAcc"), ("roc_auc_minority", "ROC-AUC"), ("pr_auc_minority", "PR-AUC"),
           ("f_measure", "F-measure"), ("mcc", "MCC"), ("recall_minority", "Recall"), ("specificity", "Specificity")]
LABEL = dict(METRICS)
TEST_METRICS = ["gmean1", "auc", "roc_auc_minority", "pr_auc_minority", "f_measure"]


# ------------------------------------------------------------------ data
def _fetch(kind, key):
    """(X DataFrame, labels) from OpenML."""
    from sklearn.datasets import fetch_openml
    d = fetch_openml(data_id=key, as_frame=True, parser="auto") if kind == "openml_id" else \
        fetch_openml(name=key, version=1, as_frame=True, parser="auto")
    return d.data.apply(pd.to_numeric, errors="coerce").astype(float), d.target.astype(str).str.strip()


def download(dest: Path):
    X, lab = _fetch(*INFO["source"])
    minority = lab.value_counts().idxmin()
    y = (lab == minority).astype(int).to_numpy()
    n, d, n_min = INFO["n"], INFO["d"], INFO["n_min"]
    if X.shape != (n, d) or int(y.sum()) != n_min:
        raise SystemExit(f"unexpected data: shape {X.shape}, minority {int(y.sum())} (expected {(n, d)}, {n_min})")
    df = X.copy()
    df.columns = [f"f{i + 1}" for i in range(d)]
    df["target"] = y
    dest.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest / f"{DS}.csv.gz", index=False)
    digest = hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
    print(f"{DS}: {n} samples, {d} features, {n_min} minority (label {minority!r}), IR {(n - n_min) / n_min:.2f}, "
          f"missing values {int(df.isna().sum().sum())}; sha256 of the CSV {digest}")


def load(data: Path, quick: bool):
    """X, y; quick = smoke test of the pipeline (3 folds) on a stratified 15% subsample of large data."""
    df = pd.read_csv(data / f"{DS}.csv.gz")
    y = df.pop("target").to_numpy(int)
    X = df.to_numpy(float)
    if quick and len(y) > 2000:
        idx, _ = train_test_split(np.arange(len(y)), train_size=0.15, stratify=y, random_state=0)
        X, y = X[idx], y[idx]
    return X, y


# ------------------------------------------------------------------ experiment
def task(part, X, y, rep, fold, tr, te, name, seed, n_iter, inner, all_models):
    row = dict(dataset=DS, part=part, repeat=rep, fold=fold, model=name, seed=seed, n_train=len(tr), n_test=len(te))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            row.update(tune_and_evaluate(name, X[tr], y[tr], X[te], y[te], seed, n_iter, inner, all_models))
        row["error"] = ""
    except Exception as exc:                                        # recorded, never silently dropped
        row["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return row


def run(a):
    models = [m for m in a.models.split(",") if m]
    all_models = {**RVFL_MODELS, **ABLATION_MODELS, **CANDIDATE_MODELS, **CONTROL_MODELS, **PROPOSED_MODELS}
    quick = a.mode == "quick"
    X, y = load(Path(a.data), quick)
    n_splits, n_repeats, inner, n_iter, _ = MODES["quick" if quick else "cv10x5"]
    tasks = []
    outer = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=a.seed)
    for k, (tr, te) in enumerate(outer.split(X, y)):
        rep, fold = divmod(k, n_splits)
        if (a.repeat is None or rep == a.repeat) and (a.fold is None or fold == a.fold):
            tasks += [("cv", X, y, rep, fold, tr, te, m, a.seed + 1000 * rep + fold, n_iter, inner, all_models)
                      for m in models]
    print(f"{DS}: X {X.shape}, minority {int(y.sum())}; {len(tasks)} tasks", flush=True)
    t0 = time.perf_counter()
    rows = pd.DataFrame(Parallel(n_jobs=a.jobs, verbose=5)(delayed(task)(*t) for t in tasks))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    csv = out / "main_results.csv"
    rows.to_csv(csv, mode="a", header=not csv.exists(), index=False)
    print(f"{len(tasks)} tasks in {time.perf_counter() - t0:.0f}s, {(rows.error != '').sum()} errors")
    print(rows[rows.error != ""][["model", "error"]].to_string() if (rows.error != "").any() else "no errors")


# ------------------------------------------------------------------ statistics
def corrected_t(d, n_tr, n_te):
    """Corrected resampled t-test for r x k-fold CV (Nadeau & Bengio 2003; Bouckaert & Frank 2004)."""
    d = np.asarray(d, float)
    v = d.var(ddof=1)
    if v == 0:
        return 0.0, (1.0 if d.mean() == 0 else 0.0)
    t = d.mean() / np.sqrt((1.0 / len(d) + n_te / n_tr) * v)
    return float(t), float(2 * stats.t.sf(abs(t), len(d) - 1))


def compare(ok, others):
    """CS-LOO-RVFL minus each model over the outer folds, per metric."""
    rows = []
    n_tr, n_te = ok.n_train.mean(), ok.n_test.mean()
    for m, _ in METRICS:
        if m not in TEST_METRICS:
            continue
        S = ok.pivot_table(index=["repeat", "fold"], columns="model", values=m)
        if PROPOSED not in S:
            continue
        W = wilcoxon_vs(S[[PROPOSED] + [c for c in others if c in S]].dropna(), PROPOSED).set_index("competitor")
        res = []
        for c in [c for c in others if c in S]:
            pair = S[[PROPOSED, c]].dropna()
            d = pair[PROPOSED] - pair[c]
            t, p = corrected_t(d, n_tr, n_te)
            res.append(dict(metric=m, model=c, mean_diff=d.mean(), wins=int((d > 1e-12).sum()),
                            ties=int((d.abs() <= 1e-12).sum()), losses=int((d < -1e-12).sum()), t=t, p=p,
                            p_wilcoxon_holm=W.loc[c, "p_holm"] if c in W.index else np.nan))
        if res:
            ph = holm([r["p"] for r in res])
            for r, q in zip(res, ph):
                r["p_holm"] = q
            rows += res
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ report
def report(out: Path):
    R = pd.read_csv(out / "main_results.csv")
    R["error"] = R["error"].fillna("")
    if "part" not in R:
        R["part"] = "cv"
    R = R.drop_duplicates(["part", "repeat", "fold", "model"], keep="last")
    okall = R[R.error == ""].copy()
    okall["time"] = okall.tune_time + okall.fit_time
    ok = okall[okall.part == "cv"].copy()
    n, d, n_min = INFO["n"], INFO["d"], INFO["n_min"]
    competitors = [m for m in ok.model.unique() if m not in PROPOSED_MODELS]
    ablations = [m for m in ok.model.unique() if m in PROPOSED_MODELS and m != PROPOSED]
    g = ok.groupby("model")
    mean, sd = 100 * g[[m for m, _ in METRICS]].mean(), 100 * g[[m for m, _ in METRICS]].std()
    ranks = {m: ok.pivot_table(index=["repeat", "fold"], columns="model", values=m).rank(axis=1, ascending=False)
             .mean().round(2) for m in ["gmean1", "roc_auc_minority"]}
    order = mean["gmean1"].sort_values(ascending=False).index
    T = pd.DataFrame({lab: mean[m].round(2).astype(str) + " +- " + sd[m].round(2).astype(str) for m, lab in METRICS})
    T.insert(0, "rank G-mean", ranks["gmean1"]); T.insert(1, "rank ROC-AUC", ranks["roc_auc_minority"])
    T["time (s)"] = g["time"].mean().round(1)
    C = compare(ok, competitors)
    A = compare(ok, ablations)
    C.to_csv(out / "comparison_competitors.csv", index=False)
    A.to_csv(out / "comparison_ablations.csv", index=False)
    ok.groupby("model")[[m for m, _ in METRICS]].agg(["mean", "std"]).to_csv(out / "summary.csv")

    def block(Cm, title):
        lines = [f"\n### {title}\n"]
        for m in TEST_METRICS:
            S = Cm[Cm.metric == m].sort_values("mean_diff")
            if S.empty:
                continue
            S = S.assign(mean_diff=(100 * S.mean_diff).round(2), t=S.t.round(2), p_holm=S.p_holm.round(4),
                         p_wilcoxon_holm=S.p_wilcoxon_holm.round(4))
            lines += [f"\n{LABEL[m]}: CS-LOO-RVFL minus model (points), folds won/tied/lost of {len(ok.groupby(['repeat', 'fold']))}, "
                      "corrected resampled t-test (Holm); Wilcoxon over folds (Holm) is descriptive\n",
                      S[["model", "mean_diff", "wins", "ties", "losses", "t", "p_holm", "p_wilcoxon_holm"]]
                      .to_markdown(index=False)]
        return lines

    rank_p = int((mean["gmean1"].rank(ascending=False))[PROPOSED]) if PROPOSED in mean.index else -1
    sig = lambda m, s: int(((C.metric == m) & (C.p_holm < 0.05) & (np.sign(C.mean_diff) == s)).sum()) if len(C) else 0
    lines = [f"# Real-world study: {INFO['title']}, {ok.model.nunique()} models\n",
             f"{n:,} {INFO['unit']}, {d} features, {n_min} {INFO['minority']} (minority, positive class), "
             f"IR {(n - n_min) / n_min:.1f}. "
             f"Outer folds: {ok.groupby(['repeat', 'fold']).ngroups}; tasks: {len(ok)} successful, "
             f"{(R.error != '').sum()} failed. Same models, tuning, preprocessing and metrics as the main study.\n",
             "## Summary\n",
             f"* {PROPOSED}: mean G-mean {mean.loc[PROPOSED, 'gmean1']:.2f}% (rank {rank_p} of {len(mean)} by mean; "
             f"average per-fold rank {ranks['gmean1'][PROPOSED]}), ROC-AUC {mean.loc[PROPOSED, 'roc_auc_minority']:.2f}%."
             if PROPOSED in mean.index else "",
             *[f"* {LABEL[m]}: significantly better than {sig(m, 1)} and significantly worse than {sig(m, -1)} of "
               f"{len(competitors)} competitors (corrected resampled t-test, Holm, alpha = 0.05)." for m in TEST_METRICS],
             "\n## 5 x 10-fold CV: mean +- SD over the outer folds (%), sorted by mean G-mean\n",
             T.loc[order].to_markdown()]
    lines += block(C, f"{PROPOSED} vs the {len(competitors)} competitors")
    lines += block(A, f"{PROPOSED} vs its {len(ablations)} ablations (positive = the removed ingredient helps)")
    errs = R[R.error != ""]
    if len(errs):
        lines += ["\n## Failed tasks\n", errs[["part", "repeat", "fold", "model", "error"]].to_markdown(index=False)]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    figures(ok, mean, sd, C, competitors, out)


def figures(ok, mean, sd, C, competitors, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
    WIN, LOSS, HI = "#257de0", "#ec4647", "#f47230"
    CELL = {"better": "#1b64be", "ns": "#ebebeb", "worse": "#c62828"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": TEXT,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": TEXT})
    n_f = ok.groupby(["repeat", "fold"]).ngroups
    short = lambda s: s.replace(" (balanced)", " (bal.)").replace("AIG-IFRVFL (GIF)", "AIG-IFRVFL (earlier model)")

    # 1. win / loss against the competitors
    G = C[C.metric == "gmean1"].set_index("model")
    order = sorted(G.index, key=lambda c: (G.loc[c, "wins"] - G.loc[c, "losses"], G.loc[c, "mean_diff"]))
    fig = plt.figure(figsize=(15, 9.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.05, left=0.17, right=0.985, top=0.8, bottom=0.17)
    ax, axm = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    for i, c in enumerate(order):
        w, l = G.loc[c, "wins"], G.loc[c, "losses"]
        ax.barh(i, w, color=WIN, height=0.62, edgecolor="white")
        ax.barh(i, -l, color=LOSS, height=0.62, edgecolor="white")
        ax.text(w + 0.6, i, f"{w}", va="center", fontsize=9.5)
        if l:
            ax.text(-l - 0.6, i, f"{l}", va="center", ha="right", fontsize=9.5)
    ax.axvline(0, color=TEXT, lw=1)
    ax.set_xlim(-(G.losses.max() * 1.15 + 3), max(G.wins.max(), 10) * 1.12)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([short(c) for c in order]); ax.set_ylim(len(order) - 0.5, -0.5)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{abs(v):.0f}"))
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"number of outer folds (of {n_f})")
    ax.set_title("A   Folds won and lost in G-mean", loc="left", fontsize=12, fontweight="bold", pad=26)
    ax.text(-0.5, -0.95, "◀ competitor better", ha="right", va="bottom", fontsize=9.5)
    ax.text(0.5, -0.95, "CS-LOO-RVFL better ▶", ha="left", va="bottom", fontsize=9.5)
    for j, m in enumerate(TEST_METRICS):
        Mm = C[C.metric == m].set_index("model")
        for i, c in enumerate(order):
            r = Mm.loc[c]
            o = "ns" if r.p_holm >= 0.05 else ("better" if r.mean_diff > 0 else "worse")
            axm.add_patch(plt.Rectangle((j - 0.47, i - 0.43), 0.94, 0.86, color=CELL[o], lw=0))
            axm.text(j, i, f"{int(r.wins)}–{int(r.losses)}", ha="center", va="center", fontsize=9.5,
                     color="white" if o != "ns" else TEXT, fontweight="bold" if o != "ns" else "normal")
    axm.set_xlim(-0.5, len(TEST_METRICS) - 0.5); axm.set_ylim(len(order) - 0.5, -0.5)
    axm.set_xticks(range(len(TEST_METRICS))); axm.set_xticklabels([LABEL[m] for m in TEST_METRICS]); axm.xaxis.tick_top()
    axm.set_yticks([]); axm.tick_params(length=0)
    for s in axm.spines.values():
        s.set_visible(False)
    axm.set_title("B   Significance on every metric (cells: folds won–lost)", loc="left", fontsize=12,
                  fontweight="bold", pad=30)
    fig.legend(handles=[Patch(color=CELL["better"], label="CS-LOO-RVFL significantly better"),
                        Patch(color=CELL["ns"], label="no significant difference"),
                        Patch(color=CELL["worse"], label="competitor significantly better")],
               loc="lower right", bbox_to_anchor=(0.985, 0.06), ncol=3, frameon=False, fontsize=9.5)
    n, n_min = INFO["n"], INFO["n_min"]
    fig.text(0.012, 0.975, f"{INFO['short']} (real world, IR {(n - n_min) / n_min:.1f}): CS-LOO-RVFL against "
             f"{len(competitors)} competitors", fontsize=17, fontweight="bold", va="top")
    fig.text(0.012, 0.935, f"{n:,} {INFO['unit']}, {n_min} {INFO['minority']}; 5 × 10-fold cross-validation with the "
             "protocol of the main study. Significance: corrected resampled t-test, Holm-corrected, p < 0.05.",
             fontsize=11, color=MUTED, va="top")
    rp = int(mean["gmean1"].rank(ascending=False)[PROPOSED])
    fig.text(0.012, 0.9, f"CS-LOO-RVFL: mean G-mean {mean.loc[PROPOSED, 'gmean1']:.2f}% (rank {rp} of {len(mean)}), "
             f"ROC-AUC {mean.loc[PROPOSED, 'roc_auc_minority']:.2f}%.", fontsize=11, va="top")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_rw_winloss.{ext}", dpi=200)
    plt.close(fig)

    # 2. mean +- 95% CI of G-mean and ROC-AUC for every model
    fig, axes = plt.subplots(1, 2, figsize=(14, 8.5), sharey=True)
    order = mean["gmean1"].sort_values().index
    for ax, (m, lab) in zip(axes, [("gmean1", "G-mean (%)"), ("roc_auc_minority", "ROC-AUC (%)")]):
        ci = 1.96 * sd[m] / np.sqrt(n_f)
        for i, c in enumerate(order):
            col = HI if c == PROPOSED else ("#257de0" if c in PROPOSED_MODELS else "#666666")
            ax.errorbar(mean.loc[c, m], i, xerr=ci[c], fmt="o", color=col, ms=6, capsize=0, lw=1.5)
        ax.set_xlabel(lab); ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels([short(c) for c in order])
    for t in axes[0].get_yticklabels():
        if t.get_text() == PROPOSED:
            t.set_fontweight("bold")
    fig.suptitle(f"{INFO['short']}: mean and approximate 95% interval over the outer folds (orange: CS-LOO-RVFL; blue: its ablations)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_rw_scores.{ext}", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    ap.add_argument("--download", default=None, help="fetch the dataset into this folder and exit")
    ap.add_argument("--data", default="data_rw")
    ap.add_argument("--repeat", type=int, default=None)
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--mode", choices=["paper", "quick"], default="paper")
    ap.add_argument("--models", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    set_dataset(a.dataset)
    a.out = a.out or f"results/realworld_{a.dataset}"
    if a.download:
        download(Path(a.download))
    elif a.report_only:
        report(Path(a.out))
    else:
        if not a.models:
            raise SystemExit("--models is required")
        run(a)


if __name__ == "__main__":
    main()
