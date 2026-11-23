"""
Compare the proposed model, run on its own, with the cached results of every other model.

    python run_experiments.py --models "AIG-IFRVFL (GIF)" --out results/proposed
    python run_noise.py --models "AIG-IFRVFL (GIF)" --schemes random --out results/noise_proposed
    python compare_proposed.py

All runs use the same seed and therefore the same outer folds, so the per-dataset comparisons are paired.
Optional inputs, used when present: results/balanced (class-balanced ML baselines), results/noise_minority
(minority-only noise) and results/application_proposed (heart-failure application, paired over folds).
Writes results/proposed/COMPARISON.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

from experiment_utils import average_ranks, dataset_means, wilcoxon_vs
from run_experiments import ABLATION_MEANING, PROPOSED

METRICS = ["accuracy", "auc", "f_measure", "gmean1", "gmean2"]


def load(path):
    r = pd.read_csv(path)
    r["error"] = r["error"].fillna("")
    return r[r.error == ""]


def section(ok, title, lines):
    models = [PROPOSED] + sorted(m for m in ok.model.unique() if m != PROPOSED)
    lines.append(f"\n## {title}\n")
    means = pd.DataFrame({m: 100 * dataset_means(ok, m, models).mean() for m in METRICS})
    ranks = pd.DataFrame({m: average_ranks(dataset_means(ok, m, models)) for m in METRICS})
    tab = means.round(2).astype(str) + " (" + ranks.round(2).astype(str) + ")"
    lines += ["Mean over datasets, % (average rank among these models)\n",
              tab.loc[means["auc"].sort_values(ascending=False).index].to_markdown()]
    # Holm correction within two separate families: competing models, and ablations of the AIG models
    ablations = [m for m in models[1:] if m in ABLATION_MEANING or m.startswith("AIG ")]
    families = [("competing models", [m for m in models[1:] if m not in ablations]), ("ablations", ablations)]
    for metric in ["auc", "gmean1", "accuracy"]:
        for family, members in families:
            if not members:
                continue
            w = wilcoxon_vs(dataset_means(ok, metric, [PROPOSED] + members), PROPOSED)
            w["mean_diff"] = (100 * w["mean_diff"]).round(2)
            lines += [f"\n{PROPOSED} minus each of the {family}, {metric} (percentage points; Wilcoxon, Holm within "
                      f"the {len(members)} {family})\n",
                      w[["competitor", "mean_diff", "wins", "ties", "losses", "p_holm"]].round(4).to_markdown(index=False)]


def main(root="results"):
    root = Path(root)
    lines = [f"# {PROPOSED} against the cached results\n"]
    prop = load(root / "proposed" / "main_results.csv")
    base = load(root / "main" / "main_results.csv")
    if (root / "balanced" / "main_results.csv").exists():
        base = pd.concat([base, load(root / "balanced" / "main_results.csv")], ignore_index=True)
    ok = pd.concat([base[base.model != PROPOSED], prop], ignore_index=True)
    ok = ok[ok.dataset.isin(prop.dataset.unique())]
    section(ok, f"Main study ({ok.dataset.nunique()} datasets)", lines)

    noise_prop = root / "noise_proposed" / "main_results.csv"
    if noise_prop.exists():
        np_ok, nb_ok = load(noise_prop), load(root / "noise" / "main_results.csv")
        nz = pd.concat([nb_ok[nb_ok.model != PROPOSED], np_ok], ignore_index=True)
        nz = nz[nz.dataset.isin(np_ok.dataset.unique())]
        for (scheme, rate), sub in nz.groupby(["scheme", "rate"]):
            section(sub, f"Label noise: {scheme} {rate:.0%}", lines)
    minority = root / "noise_minority" / "main_results.csv"
    if minority.exists():
        mz = load(minority)
        for (scheme, rate), sub in mz.groupby(["scheme", "rate"]):
            if sub.model.nunique() > 1 and PROPOSED in set(sub.model):
                section(sub, f"Minority-only label noise: {scheme} {rate:.0%}", lines)
    app = root / "application_proposed" / "main_results.csv"
    if app.exists():
        ap = load(app)
        g = ap.groupby("model")[METRICS]
        T = (100 * g.mean()).round(2).astype(str) + " (" + (100 * g.std()).round(2).astype(str) + ")"
        order = g.mean()["auc"].sort_values(ascending=False).index
        lines += ["\n## Heart-failure application: mean (SD) over folds, %\n", T.loc[order].to_markdown()]
        if PROPOSED in set(ap.model):
            F = ap.pivot_table(index="fold", columns="model", values="auc")
            rows = []
            for m in F.columns.drop(PROPOSED):
                d = (F[PROPOSED] - F[m]).dropna()
                p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
                rows.append(dict(competitor=m, mean_diff=round(100 * d.mean(), 2), wins=int((d > 0).sum()),
                                 losses=int((d < 0).sum()), p=round(p, 4)))
            lines += [f"\n{PROPOSED} minus each model, AUC over folds (Wilcoxon, uncorrected)\n",
                      pd.DataFrame(rows).to_markdown(index=False)]
    out = root / "proposed" / "COMPARISON.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("written:", out.resolve())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
