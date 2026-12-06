"""
Real-world case study: TYLCV virulence (severe vs mild strains; DeepTYLCV data, Plant Communications 2026).

    python run_case_study.py --part cv --repeat 0     # protocol A, one repeat of the 5 x 10-fold CV (one CI job)
    python run_case_study.py --part test              # protocol B, independent test set, 5 seeds (one CI job)
    python run_case_study.py --report-only            # REPORT.md from <out>/main_results.csv

Single protocol: the models, search spaces, inner tuning (stratified 3-fold random search, 20 configurations,
selected by G-mean), preprocessing (training-fold median imputation and min-max scaling) and metrics are exactly
those of the main study (run_experiments.tune_and_evaluate); the minority class (mild) is the positive class.
A  5 x stratified 10-fold CV on the training set (as for every benchmark dataset).
B  the original group-aware split: tuned on the whole training set, evaluated once on the independent test set,
   repeated with 5 seeds (random hidden layers / tree seeds / inner folds).
"""
from __future__ import annotations

import argparse
import gzip
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedStratifiedKFold

from experiment_utils import METRIC_LABEL, wilcoxon_vs
from run_experiments import (CANDIDATE_MODELS, CONTROL_MODELS, MODES, PROPOSED, PROPOSED_MODELS, RVFL_MODELS,
                             ABLATION_MODELS, tune_and_evaluate)

DATA = Path(__file__).resolve().parent / "data_case_study"
DS = "TYLCV"
# published reference values on the same independent test set (DeepTYLCV paper, text of p. 4; PLM embeddings)
PUBLISHED = {"PTAB embedding + DeepTYLCV framework (best single embedding)":
             dict(balanced_accuracy=0.8677, roc_auc_minority=0.9486, mcc=0.4767)}
REPORT_METRICS = ["gmean1", "balanced_accuracy", "roc_auc_minority", "mcc", "f_measure", "pr_auc_minority",
                  "recall_minority", "specificity"]
LABEL = {**METRIC_LABEL, "balanced_accuracy": "BAcc", "mcc": "MCC", "recall_minority": "Recall (mild)",
         "specificity": "Specificity (severe)"}


def read_arff(path):
    """ARFF with comma- or whitespace-separated values; last attribute = class."""
    opener = gzip.open if str(path).endswith(".gz") else open
    rows = []
    with opener(path, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            s = line.strip()
            if s and not s.startswith(("@", "%")):
                rows.append(re.split(r"[,\s]+", s))
    X = np.array([[float(v) for v in r[:-1]] for r in rows])
    y = np.array([r[-1] for r in rows])
    return X, y


AA = "ARNDCQEGHILKMFPSTWYV"            # order of the first 20 ARFF columns (amino-acid composition, %)


def read_fasta(path):
    recs, head, seq = [], None, []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if head is not None:
                    recs.append((head, "".join(seq)))
                head, seq = line[1:], []
            elif line:
                seq.append(line)
    recs.append((head, "".join(seq)))
    return recs


def load_part(part):
    """Descriptors from the ARFF file, labels from the FASTA headers ('Severe_...' / 'Mild_...').

    The class column of the distributed ARFF files is not aligned with its rows (all 'Protein-A' first, then all
    'Protein-B', while mild ORFs are interleaved in the row order), which mislabels 18% (train) / 13.5% (test) of
    the ORFs.  The rows themselves follow the FASTA order: this is verified here by recomputing the amino-acid
    composition of every sequence and comparing it with the first 20 descriptor columns."""
    X, _ = read_arff(DATA / f"tylcv_{part}.arff.gz")
    recs = read_fasta(DATA / f"tylcv_{part}.fasta.gz")
    if len(recs) != len(X):
        raise ValueError(f"{part}: {len(recs)} sequences but {len(X)} descriptor rows")
    aac = np.array([[100.0 * s.count(a) / max(len(s), 1) for a in AA] for _, s in recs])
    if np.abs(aac - X[:, :20]).max() > 1e-3:
        raise ValueError(f"{part}: descriptor rows are not in FASTA order")
    y = np.array([0 if h.lower().startswith("severe") else 1 if h.lower().startswith("mild") else -1 for h, _ in recs])
    if (y < 0).any():
        raise ValueError(f"{part}: header without Severe/Mild label")
    return X, y


def load():
    """(X_train, y_train, X_test, y_test, class names); class 1 = mild (minority, positive)."""
    X_tr, y_tr = load_part("train")
    X_te, y_te = load_part("test")
    return X_tr, y_tr, X_te, y_te, np.array(["severe", "mild"])


def task(part, rep, fold, X_tr, y_tr, X_te, y_te, name, seed, n_iter, all_models):
    row = dict(dataset=DS, part=part, repeat=rep, fold=fold, model=name, seed=seed)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            row.update(tune_and_evaluate(name, X_tr, y_tr, X_te, y_te, seed, n_iter, 3, all_models))
        row["error"] = ""
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return row


def report(R, out):
    ok = R[R.error == ""]
    lines = [f"# Case study: TYLCV virulence (severe vs mild), {ok.model.nunique()} models, "
             f"{len(ok)} successful tasks, {(R.error != '').sum()} failed\n",
             "Minority class (mild strains) = positive class. Same models, tuning and metrics as the main study.\n"]
    for part, title in [("cv", "A. 5 x 10-fold CV on the training set (1,896 ORFs, IR 8.98)"),
                        ("test", "B. Independent group-aware test set (474 ORFs, IR 12.54), 5 seeds")]:
        P = ok[ok.part == part]
        if P.empty:
            continue
        g = P.groupby("model")[REPORT_METRICS]
        T = (100 * g.mean()).round(2).astype(str) + " +- " + (100 * g.std()).round(2).astype(str)
        T.columns = [LABEL[c] for c in T.columns]
        order = g.mean()["gmean1"].sort_values(ascending=False).index
        lines += [f"\n## {title}\n", "Mean +- SD over " + ("the 50 outer folds" if part == "cv" else "the 5 seeds")
                  + ", %\n", T.loc[order].to_markdown()]
        if PROPOSED in set(P.model):
            unit = ["repeat", "fold"] if part == "cv" else ["repeat"]
            for metric in ["gmean1", "roc_auc_minority", "mcc"]:
                S = P.pivot_table(index=unit, columns="model", values=metric)
                comp = [m for m in S.columns if m not in PROPOSED_MODELS]
                W = wilcoxon_vs(S[[PROPOSED] + comp].dropna(), PROPOSED)
                lines += [f"\n{PROPOSED} vs competitors, {LABEL[metric]}, paired over "
                          + ("folds" if part == "cv" else "seeds") + " (Wilcoxon, Holm)"
                          + ("; folds of repeated CV are not independent, read p-values as descriptive\n" if part == "cv"
                             else "; only 5 seeds, so p >= 0.0625 for any single comparison\n"),
                          W[["competitor", "mean_diff", "wins", "ties", "losses", "p_holm"]].round(4).to_markdown(index=False)]
        if part == "test":
            lines.append("\nPublished reference on the same test set (DeepTYLCV paper; protein-language-model "
                         "embeddings, not the 450 descriptors used here):\n")
            for k, v in PUBLISHED.items():
                lines.append(f"* {k}: " + ", ".join(f"{LABEL.get(m, m)} = {x:.4f}" for m, x in v.items()))
            lines.append("* DeepTYLCV: reported as 0.68-3.88% higher BAcc than the five best single-embedding models "
                         "on this test set (exact values only in the article's Figure 2C).")
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["cv", "test"], default=None)
    ap.add_argument("--repeat", type=int, default=None, help="protocol A: run only this repeat")
    ap.add_argument("--mode", choices=["paper", "quick"], default="paper")
    ap.add_argument("--models", required=False, default=None, help="comma-separated (default: every model given)")
    ap.add_argument("--out", default="results/case_study")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    csv = out / "main_results.csv"
    if not a.report_only:
        if not a.models:
            raise SystemExit("--models is required")
        models = [m for m in a.models.split(",") if m]
        all_models = {**RVFL_MODELS, **ABLATION_MODELS, **CANDIDATE_MODELS, **CONTROL_MODELS, **PROPOSED_MODELS}
        X_tr, y_tr, X_te, y_te, classes = load()
        print(f"train {X_tr.shape}, counts {np.bincount(y_tr)}; test {X_te.shape}, counts {np.bincount(y_te)}; "
              f"classes {list(classes)}")
        n_splits, n_repeats, _, n_iter, _ = MODES["quick" if a.mode == "quick" else "cv10x5"]
        tasks = []
        if a.part in (None, "cv"):
            outer = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=a.seed)
            for k, (tr, te) in enumerate(outer.split(X_tr, y_tr)):
                rep, fold = divmod(k, n_splits)
                if a.repeat is None or rep == a.repeat:
                    tasks += [("cv", rep, fold, X_tr[tr], y_tr[tr], X_tr[te], y_tr[te], m, a.seed + 1000 * rep + fold,
                               n_iter, all_models) for m in models]
        if a.part in (None, "test"):
            for s in range(1 if a.mode == "quick" else 5):
                tasks += [("test", s, -1, X_tr, y_tr, X_te, y_te, m, a.seed + 7919 * (s + 1), n_iter, all_models)
                          for m in models]
        t0 = time.perf_counter()
        rows = pd.DataFrame(Parallel(n_jobs=a.jobs)(delayed(task)(*t) for t in tasks))
        rows.to_csv(csv, mode="a", header=not csv.exists(), index=False)
        print(f"{len(tasks)} tasks in {time.perf_counter() - t0:.0f}s, {(rows.error != '').sum()} errors")
    R = pd.read_csv(csv)
    R["error"] = R["error"].fillna("")
    report(R, out)


if __name__ == "__main__":
    main()
