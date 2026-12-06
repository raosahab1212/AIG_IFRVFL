"""
Label-noise robustness of AIG-IFRVFL (tuned) and its IF components, nested CV on KEEL data.

    python run_noise.py                                  # 10-fold CV, inner 3-fold, N_ITER 20
    python run_noise.py --mode quick                     # smoke test
    python run_noise.py --noise 0,0.05,0.1,0.2 --schemes random,both,minority

Noise (TRAINING labels only; test folds are never touched)
* inside every outer training fold, before tuning, a fraction `rate` of the training labels is flipped:
    random    a random fraction `rate` of all training samples is flipped to the other class
    both      every class: rate * n_c samples flipped to the other class (majority->minority AND minority->majority)
    minority  minority class only: rate * n_min samples flipped minority->majority (no flood of fake minority labels)
* flips are drawn from one random permutation per (dataset, repeat, fold, class), so the flipped set at 10 % contains
  the one at 5 %, and every model sees exactly the same noisy labels.  rate 0 is run once (scheme "clean").
* the minority class of the CLEAN training fold is the evaluation minority (for rate < 0.5 it is also the noisy one).

Outputs (<out>/): main_results.csv (checkpoint per dataset), means_by_condition.csv, table_<metric>_by_noise.csv,
wilcoxon_<metric>_<scheme>_<rate>.csv (reference vs each model, Holm within condition), wilcoxon_all.csv,
robustness_<metric>.csv (Wilcoxon on degradation vs rate 0), fig_noise.png/pdf, REPORT.md.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedStratifiedKFold

from experiment_utils import METRIC_LABEL, dataset_means, describe, load_keel_dir, wilcoxon_vs
from run_experiments import (ABLATION_MEANING, ABLATION_MODELS, CANDIDATE_MODELS, CONTROL_MODELS, MODES,
                             PROPOSED_MODELS, REFERENCE, RVFL_MODELS,
                             tune_and_evaluate)

MODELS = [REFERENCE, "AIG tuned - IF", "AIG tuned - consistency", "AIG tuned - reliability",
          "RVFL", "CW-RVFL", "GB-RVFL", "IF-RVFL", "GE-IFRVFL-CIL"]
TABLE_METRICS = ["accuracy", "auc", "f_measure", "gmean1", "gmean2"]


def conditions(rates, schemes):
    out = [("clean", 0.0)] if 0.0 in rates else []
    return out + [(s, r) for s in schemes for r in rates if r > 0]


def cond_label(scheme, rate):
    return "clean" if scheme == "clean" else f"{scheme} {rate:.0%}"


def flip_labels(y, rate, scheme, minority, seed_key):
    """Noisy copy of y and the number of flips per original class."""
    y = np.asarray(y); y_noisy = y.copy(); flipped = {}
    if rate <= 0:
        return y_noisy, flipped
    classes = np.unique(y)
    rng = np.random.default_rng(seed_key)
    if scheme == "random":                                     # uniform over all samples (nested across rates)
        idx = rng.permutation(len(y))[: int(round(rate * len(y)))]
        for i in idx:
            others = classes[classes != y[i]]
            y_noisy[i] = others[0] if len(others) == 1 else rng.choice(others)
        for c in classes:
            flipped[str(c)] = int((y[idx] == c).sum())
        return y_noisy, flipped
    perms = {c: rng.permutation(np.flatnonzero(y == c)) for c in classes}   # drawn for all classes: nested flips
    for c in classes:
        if scheme == "minority" and c != minority:
            continue
        idx = perms[c][: int(round(rate * len(perms[c])))]
        others = classes[classes != c]
        y_noisy[idx] = others[0] if len(others) == 1 else rng.choice(others, len(idx))
        flipped[str(c)] = len(idx)
    return y_noisy, flipped


def run_task(ds, X, y, rep, fold, tr, te, scheme, rate, name, seed0, n_iter, inner_splits, all_models):
    seed = seed0 + 1000 * rep + fold
    cls, cnt = np.unique(y[tr], return_counts=True); minority = cls[np.argmin(cnt)]
    y_tr, flipped = flip_labels(y[tr], rate, scheme, minority, [seed0, rep, fold, zlib.crc32(ds.encode())])
    row = dict(dataset=ds, repeat=rep, fold=fold, scheme=scheme, rate=rate, model=name, seed=seed,
               flipped_min=flipped.get(str(minority), 0), flipped_maj=sum(v for k, v in flipped.items() if k != str(minority)),
               noisy_frac=float((y_tr != y[tr]).mean()))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            row.update(tune_and_evaluate(name, X[tr], y_tr, X[te], y[te], seed, n_iter, inner_splits, all_models))
        row["error"] = ""
    except Exception as exc:                                        # recorded, never silently dropped
        row["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return row


# ------------------------------------------------------------------ reporting
def noise_figure(M, models, out):
    from make_figures import BLUE, GRAY, INK, MUTED, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, save, short
    import matplotlib.pyplot as plt
    style = {REFERENCE: dict(color=BLUE, lw=2.6, marker="o", ms=5.5, zorder=5),
             "AIG-IFRVFL (GIF)": dict(color="#e34948", lw=2.4, marker="*", ms=7, zorder=7),
             "AIG GIF - hesitation": dict(color="#f2a3a2", lw=1.4, ls="--", marker="*", ms=4.5),
             "AIG GIF - iteration": dict(color="#f2a3a2", lw=1.4, ls=":", marker="*", ms=4.5),
             "AIG GIF + refurbishment": dict(color="#8a1c1b", lw=1.6, ls="-.", marker="*", ms=5),
             "AIG GIF q=2 (Pythagorean)": dict(color="#eda100", lw=1.4, ls="--", marker="^", ms=4),
             "AIG GIF q=3 (Fermatean)": dict(color="#eda100", lw=1.4, ls=":", marker="v", ms=4),
             "AIG-IFRVFL (LOO)": dict(color="#6250d6", lw=2.4, marker="P", ms=5.5, zorder=6),
             "AIG LOO - hesitation": dict(color="#a99ff0", lw=1.4, ls="--", marker="P", ms=3.5),
             "AIG tuned - consistency": dict(color="#7fb0ea", lw=1.4, ls="--", marker="o", ms=3.5),
             "AIG tuned - reliability": dict(color="#7fb0ea", lw=1.4, ls=":", marker="s", ms=3.5),
             "AIG tuned - IF": dict(color="#7fb0ea", lw=1.4, ls="-.", marker="d", ms=3.5),
             "RVFL": dict(color=GRAY, lw=1.3, marker="s", ms=3.2),
             "CW-RVFL": dict(color=AQUA, lw=1.3, marker="^", ms=3.5),
             "GB-RVFL": dict(color=ORANGE, lw=1.3, marker="D", ms=3.2),
             "IF-RVFL": dict(color=MAGENTA, lw=1.3, marker="v", ms=3.5),
             "GE-IFRVFL-CIL": dict(color=GREEN, lw=1.3, marker="X", ms=3.5)}
    schemes = [s for s in ["random", "both", "minority"] if s in set(M.scheme)]
    metrics = ["accuracy", "auc"]
    fig, axes = plt.subplots(len(metrics), len(schemes), figsize=(4.3 * len(schemes), 3.1 * len(metrics)), squeeze=False)
    for j, sch in enumerate(schemes):
        sub = M[M.scheme.isin(["clean", sch])]
        for i, metric in enumerate(metrics):
            ax = axes[i, j]
            for m in models:
                s = sub[sub.model == m].sort_values("rate")
                ax.plot(100 * s.rate, s[metric], label=short(m), **style.get(m, dict(color=GRAY, lw=1.2)))
            ax.set_xticks(100 * np.sort(sub.rate.unique()))
            ax.set_xlabel("training-label noise rate (%)")
            if j == 0:
                ax.set_ylabel(f"{METRIC_LABEL[metric]} (mean over datasets)")
            if i == 0:
                ax.set_title({"random": "random label flips", "both": "both directions (per class)",
                              "minority": "minority -> majority only"}[sch], fontsize=9, color=INK)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save(fig, out, "fig_noise")


def report(res, models, out, conds, n_datasets):
    ok = res[res.error == ""].copy()
    lines = [f"# Label-noise robustness ({n_datasets} datasets, {len(ok)} successful outer tasks, "
             f"{(res.error != '').sum()} errors)\n",
             "Training labels flipped inside each outer training fold before tuning; test folds clean. "
             "`random` = a random fraction `rate` of all training labels is flipped.\n"]

    # dataset-level means per condition, then mean over datasets
    M = (ok.groupby(["scheme", "rate", "dataset", "model"])[TABLE_METRICS].mean()
           .groupby(["scheme", "rate", "model"]).mean().reset_index())
    M.to_csv(out / "means_by_condition.csv", index=False)
    labels = [cond_label(s, r) for s, r in conds]
    for metric in TABLE_METRICS:
        T = M.assign(cond=[cond_label(s, r) for s, r in zip(M.scheme, M.rate)]).pivot(index="model", columns="cond", values=metric)
        T.loc[models, [c for c in labels if c in T]].to_csv(out / f"table_{metric}_by_noise.csv")

    ref = REFERENCE if REFERENCE in models else models[0]
    noise_info = ok[ok.model == ref].groupby(["scheme", "rate"])[["flipped_min", "flipped_maj", "noisy_frac"]].mean()
    lines += ["## Realised noise (mean per training fold)\n", noise_info.round(3).to_markdown(), ""]

    W_all = []
    for metric in ["accuracy", "auc", "gmean1"]:
        T = pd.read_csv(out / f"table_{metric}_by_noise.csv", index_col=0)
        lines += [f"\n## {METRIC_LABEL[metric]}: mean over datasets\n", T.round(4).to_markdown()]
        for s, r in conds:
            S = dataset_means(ok[(ok.scheme == s) & (ok.rate == r)], metric, models)
            if len(S) < 2 or S.shape[1] < 2:
                continue
            w = wilcoxon_vs(S, ref)
            w.to_csv(out / f"wilcoxon_{metric}_{s}_{r:g}.csv", index=False)
            W_all.append(w.assign(metric=metric, scheme=s, rate=r, condition=cond_label(s, r), n=len(S)))
    W = pd.concat(W_all, ignore_index=True) if W_all else pd.DataFrame(columns=["metric", "competitor"])
    W.to_csv(out / "wilcoxon_all.csv", index=False)
    for metric in ["accuracy", "auc", "gmean1"] if W_all else []:
        Wm = W[W.metric == metric]
        D = Wm.pivot(index="competitor", columns="condition", values="mean_diff")
        P = Wm.pivot(index="competitor", columns="condition", values="p_holm")
        cols = [c for c in labels if c in D]
        cell = D[cols].map(lambda v: f"{v:+.4f}") + P[cols].map(lambda p: f" (p={p:.3f}{'*' if p < 0.05 else ''})")
        lines += [f"\n## Wilcoxon, {METRIC_LABEL[metric]}: {ref} minus competitor (Holm p within condition)\n",
                  cell.to_markdown()]

    # robustness: degradation from the clean condition, reference vs competitor (paired over datasets)
    rob = []
    for metric in ["auc", "gmean1"] if len(models) > 1 else []:
        clean = dataset_means(ok[ok.scheme == "clean"], metric, models)
        for s, r in conds:
            if s == "clean":
                continue
            S = dataset_means(ok[(ok.scheme == s) & (ok.rate == r)], metric, models)
            drop = (S - clean).dropna()
            w = wilcoxon_vs(drop, ref)
            rob.append(w.assign(metric=metric, condition=cond_label(s, r)))
    if rob:
        R = pd.concat(rob, ignore_index=True); R.to_csv(out / "robustness.csv", index=False)
        Rg = R[R.metric == "auc"]
        D = Rg.pivot(index="competitor", columns="condition", values="mean_diff")
        P = Rg.pivot(index="competitor", columns="condition", values="p_holm")
        cols = [c for c in labels if c in D]
        cell = D[cols].map(lambda v: f"{v:+.4f}") + P[cols].map(lambda p: f" (p={p:.3f}{'*' if p < 0.05 else ''})")
        lines += ["\n## Robustness, AUC: (drop of reference) minus (drop of competitor) relative to clean, "
                  "positive = reference degrades less (Holm p)\n", cell.to_markdown()]

    sel = ok[ok.model == ref].copy()
    P = pd.json_normalize(sel.params.map(json.loads)); P.index = sel.index
    tuned = [c for c in ["beta", "consistency", "temperature"] if c in P]
    if tuned:
        sel = sel.join(P[tuned])
        sel["cond"] = [cond_label(s, r) for s, r in zip(sel.scheme, sel.rate)]
        frac = sel.groupby("cond")[tuned].apply(lambda d: d.astype(str).agg(lambda c: c.value_counts().to_dict()))
        lines += [f"\n## {ref}: selected values per condition\n",
                  frac.loc[[c for c in labels if c in frac.index]].to_markdown()]
    meaning = {**ABLATION_MEANING, REFERENCE: "reference; beta and consistency (gamma) each tuned in {0, 1}",
               "RVFL": "RVFL", "CW-RVFL": "class-weighted RVFL", "GB-RVFL": "granular-ball RVFL",
               "IF-RVFL": "intuitionistic fuzzy RVFL", "GE-IFRVFL-CIL": "graph-embedded IF-RVFL for class imbalance (LDA)"}
    lines += ["\n## Models\n"] + [f"* `{m}`: {meaning.get(m, '')}" for m in models]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    noise_figure(M, models, out)
    return M, W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=list(MODES), default="cv10")
    ap.add_argument("--noise", default="0,0.05,0.1,0.2", help="comma-separated training-label flip rates")
    ap.add_argument("--schemes", default="random")
    ap.add_argument("--data", default=str(Path(__file__).resolve().parent / "data"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--models", default=None, help="comma-separated subset")
    ap.add_argument("--candidate", action="store_true", help="add the LOO-IF model and its ablation")
    ap.add_argument("--repeat", type=int, default=None, help="run only this repeat of the outer CV (one CI job)")
    ap.add_argument("--only", default=None, help="comma-separated dataset names (run a subset, e.g. one CI job)")
    ap.add_argument("--report-only", action="store_true", help="skip training; only rebuild the report from main_results.csv")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    n_splits, n_repeats, inner_splits, n_iter, max_ds = MODES[a.mode]
    out = Path(a.out or ("results/noise" if a.mode == "cv10" else f"results/noise_{a.mode}"))
    out.mkdir(parents=True, exist_ok=True)
    all_models = {**RVFL_MODELS, **ABLATION_MODELS, **CANDIDATE_MODELS, **CONTROL_MODELS, **PROPOSED_MODELS}
    models = [m for m in a.models.split(",") if m] if a.models else MODELS + (list(CANDIDATE_MODELS) if a.candidate else [])
    conds = conditions([float(r) for r in a.noise.split(",")], [s for s in a.schemes.split(",") if s])

    datasets = {k: (X, np.unique(y, return_inverse=True)[1]) for k, (X, y) in load_keel_dir(a.data).items()}
    if max_ds:
        datasets = dict(list(datasets.items())[:max_ds])
    if a.only:
        wanted = [d for d in a.only.split(",") if d]
        missing = [d for d in wanted if d not in datasets]
        if missing:
            raise SystemExit(f"unknown datasets: {missing}")
        datasets = {d: datasets[d] for d in wanted}
    describe(datasets).to_csv(out / "datasets.csv", index=False)
    print(f"{len(datasets)} datasets, {len(conds)} noise conditions, {len(models)} models")

    main_csv = out / "main_results.csv"
    done = pd.read_csv(main_csv) if main_csv.exists() else pd.DataFrame()
    done_keys = set(zip(done.dataset, done.repeat, done.fold, done.scheme, done.rate, done.model)) if len(done) else set()
    outer = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=a.seed)
    t_all = time.perf_counter()
    for ds, (X, y) in ({} if a.report_only else datasets).items():
        tasks = [(ds, X, y, *divmod(k, n_splits), tr, te, s, r, m, a.seed, n_iter, inner_splits, all_models)
                 for k, (tr, te) in enumerate(outer.split(X, y)) if a.repeat is None or k // n_splits == a.repeat for s, r in conds for m in models
                 if (ds, *divmod(k, n_splits), s, r, m) not in done_keys]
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
        print(res.loc[res.error != "", ["dataset", "model", "scheme", "rate", "fold", "error"]].to_string())
    if not (res.scheme == "clean").any():          # per-level CI jobs without the clean condition: merged later
        print("no clean condition in these results; report skipped")
        return
    M, W = report(res, models, out, conds, len(datasets))
    pd.set_option("display.width", 220)
    print(M.pivot_table(index="model", columns=["scheme", "rate"], values="auc").loc[models].round(4))
    print("report:", (out / "REPORT.md").resolve())


if __name__ == "__main__":
    main()
