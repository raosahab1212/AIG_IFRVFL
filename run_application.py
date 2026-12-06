"""
Application: cardiovascular disease (heart-failure mortality) prediction.

    python run_application.py

Data: UCI "Heart failure clinical records" (299 patients, 12 clinical features, DEATH_EVENT 96 / 203),
file heart_failure_clinical_records_dataset.csv in ./data (fetched by download_keel.py).  Every model of the main
comparison is evaluated with the same protocol: stratified 10-fold CV, inner 3-fold random search (20
configurations, G-mean), min-max normalisation fitted on the training folds.

Outputs (results/application/): main_results.csv, table_application.csv, fig_application_radar.png/pdf, REPORT.md.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from run_experiments import (PREVIOUS, PROPOSED_MODELS, CONTROL_MODELS, IMB_COMPETITORS, CANDIDATE_MODELS, COMPETITORS, ML_BALANCED, ML_BASELINES, PROPOSED, REFERENCE,
                             RVFL_MODELS, run_task)

FILE = "heart_failure_clinical_records_dataset.csv"
METRICS = ["accuracy", "auc", "f_measure", "gmean1", "gmean2"]
LABEL = {"accuracy": "Accuracy", "auc": "AUC", "f_measure": "F-measure", "gmean1": "G-mean1", "gmean2": "G-mean2"}


def radar(T, models, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from make_figures import save, short
    ang = np.linspace(0, 2 * np.pi, len(METRICS), endpoint=False).tolist(); ang += ang[:1]
    fig = plt.figure(figsize=(6.2, 5.2)); ax = fig.add_subplot(111, polar=True)
    cmap = plt.get_cmap("tab20")
    for i, m in enumerate(models):
        v = [100 * T.loc[m, f"{k}_mean"] for k in METRICS]; v += v[:1]
        ax.plot(ang, v, lw=2.6 if m == REFERENCE else 1.0, color="#2a78d6" if m == REFERENCE else cmap(i % 20),
                label=short(m), zorder=5 if m == REFERENCE else 2)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels([LABEL[k] for k in METRICS], fontsize=8)
    ax.set_ylim(0, 100); ax.tick_params(axis="y", labelsize=7)
    ax.legend(loc="center left", bbox_to_anchor=(1.12, 0.5), frameon=False, fontsize=7)
    save(fig, out, "fig_application_radar")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path(__file__).resolve().parent / "data"))
    ap.add_argument("--out", default="results/application")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--candidate", action="store_true", help="add the proposed CS-LOO-RVFL, the earlier AIG-IFRVFL (GIF) and the imbalance competitors")
    ap.add_argument("--balanced", action="store_true", help="add class-balanced versions of the ML baselines")
    ap.add_argument("--mode", choices=["full", "quick"], default="full", help="quick: 3 folds, 3 configurations")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(Path(a.data) / FILE)
    y = df.pop("DEATH_EVENT").to_numpy().astype(int); X = df.to_numpy(dtype=float)
    models = (ML_BASELINES + (ML_BALANCED if a.balanced else []) + COMPETITORS + list(RVFL_MODELS)
              + (IMB_COMPETITORS + [PREVIOUS, PROPOSED] if a.candidate else []))
    all_models = {**RVFL_MODELS, **CANDIDATE_MODELS, **CONTROL_MODELS, **PROPOSED_MODELS}
    n_splits, n_iter = (3, 3) if a.mode == "quick" else (10, 20)
    main_csv = out / "main_results.csv"
    done = pd.read_csv(main_csv) if main_csv.exists() else pd.DataFrame()
    done_keys = set(zip(done.fold, done.model)) if len(done) else set()
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=a.seed)
    tasks = [("heart_failure", X, y, 0, k, tr, te, m, a.seed, n_iter, 3, all_models)
             for k, (tr, te) in enumerate(cv.split(X, y)) for m in models if (k, m) not in done_keys]
    t0 = time.perf_counter()
    if tasks:
        rows = pd.DataFrame(Parallel(n_jobs=a.jobs)(delayed(run_task)(*t) for t in tasks))
        rows.to_csv(main_csv, mode="a", header=not main_csv.exists(), index=False)
    print(f"{len(tasks)} tasks in {time.perf_counter() - t0:.0f}s")
    res = pd.read_csv(main_csv); res["error"] = res["error"].fillna("")
    ok = res[(res.error == "") & res.model.isin(models)]
    g = ok.groupby("model")[METRICS + ["fit_time"]]
    T = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std")).loc[models]
    T = T.sort_values("auc_mean", ascending=False)
    T.to_csv(out / "table_application.csv")
    radar(T, list(T.index), out)
    lines = [f"# Cardiovascular disease application (299 patients, 10-fold CV, {len(ok)} tasks, "
             f"{(res.error != '').sum()} errors)\n"]
    cells = pd.DataFrame({LABEL[k]: (100 * T[f"{k}_mean"]).round(2).astype(str) + " (" +
                          (100 * T[f"{k}_std"]).round(2).astype(str) + ")" for k in METRICS})
    lines.append(cells.to_markdown())
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(cells.to_string())


if __name__ == "__main__":
    main()
