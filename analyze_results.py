"""
Paper tables and statistics of CS-LOO-RVFL from the merged results of a GitHub Actions run.

    python analyze_results.py [results dir]      # default "results"; writes <results>/PAPER_RESULTS.md

Inputs (any missing part is skipped): all_main/main_results.csv (main study), all_noise/main_results.csv
(label noise), application_proposed/main_results.csv (heart failure), loo_study/REPORT.md.
Statistics: per-dataset means over all outer folds and repeats; average ranks; Friedman / Iman-Davenport with
the Nemenyi critical difference; Wilcoxon signed-rank tests of CS-LOO-RVFL against every model with Holm
correction applied separately within the competing models and within the ablations.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiment_utils import (METRIC_LABEL, average_ranks, dataset_means, friedman_iman_davenport, nemenyi_cd,
                              wilcoxon_vs)
from run_experiments import ABLATION_MEANING, PREVIOUS, PROPOSED, PROPOSED_MODELS

KEY = ["gmean1", "roc_auc_minority", "auc", "f_measure", "pr_auc_minority"]   # G-mean first: the selection metric


def load(path):
    r = pd.read_csv(path)
    r["error"] = r["error"].fillna("")
    return r


def family_tests(ok, models, lines, metrics=KEY):
    ablations = [m for m in models if m in PROPOSED_MODELS and m != PROPOSED]
    competitors = [m for m in models if m not in PROPOSED_MODELS]
    for family, members in [("competing models", competitors), ("ablations", ablations)]:
        if not members:
            continue
        lines.append(f"\n### {PROPOSED} vs the {family} (Wilcoxon signed-rank, Holm within the {len(members)} {family})\n")
        cols = []
        for metric in metrics:
            S = dataset_means(ok, metric, [PROPOSED] + members)
            w = wilcoxon_vs(S, PROPOSED).set_index("competitor")
            cols.append((METRIC_LABEL[metric], w.apply(lambda r: f"{100 * r.mean_diff:+.2f} ({int(r.wins)}/{int(r.ties)}/"
                                                                 f"{int(r.losses)}) p={r.p_holm:.3g}"
                                                                 f"{'*' if r.p_holm < 0.05 else ''}", axis=1)))
        T = pd.DataFrame(dict(cols))
        if family == "ablations":
            T.insert(0, "removed / changed", [ABLATION_MEANING.get(m, "") for m in T.index])
        lines.append(T.to_markdown())
    lines.append("\nEntries: mean difference in percentage points (wins/ties/losses over datasets), Holm-adjusted p; "
                 "* = significant at 0.05.")


def main_study(r, lines):
    ok = r[r.error == ""]
    models = [PROPOSED] + [m for m in ok.model.unique() if m != PROPOSED]
    n_ds, n_rep = ok.dataset.nunique(), ok["repeat"].nunique()
    lines.append(f"\n## Main study: {n_ds} datasets, {n_rep} x stratified 10-fold CV, {len(models)} models, "
                 f"{len(ok)} successful outer tasks, {(r.error != '').sum()} failed\n")
    if (r.error != "").any():
        E = r[r.error != ""].groupby(["model"]).size().rename("failed tasks")
        lines += ["Failed tasks per model (excluded):\n", E.to_frame().to_markdown()]
    means = pd.DataFrame({METRIC_LABEL[m]: 100 * dataset_means(ok, m, models).mean() for m in KEY + ["accuracy"]})
    ranks = pd.DataFrame({METRIC_LABEL[m]: average_ranks(dataset_means(ok, m, models)) for m in KEY})
    ranks["mean rank"] = ranks.mean(axis=1)
    T = means.round(2).astype(str)
    for c in ranks.columns[:-1]:
        T[c] = T[c] + " (" + ranks[c].round(2).astype(str) + ")"
    T["mean rank"] = ranks["mean rank"].round(2)
    T = T.loc[ranks["mean rank"].sort_values().index]
    lines += ["### Mean over datasets, % (average rank)\n", T.to_markdown()]
    stat = []
    for m in KEY:
        S = dataset_means(ok, m, models)
        fr = friedman_iman_davenport(S)
        stat.append(dict(metric=METRIC_LABEL[m], N=fr["N"], k=fr["k"], chi2=round(fr["chi2"], 2), p=fr["p_chi2"],
                         F_ID=round(fr["F_ID"], 2), p_ID=fr["p_ID"], CD=round(nemenyi_cd(S.shape[1], S.shape[0]), 3),
                         best=average_ranks(S).index[0]))
    lines += ["\n### Friedman / Iman-Davenport and Nemenyi critical difference\n", pd.DataFrame(stat).to_markdown(index=False)]
    family_tests(ok, models, lines)
    if n_rep > 1:      # stability of the headline comparison across the repeats of the outer CV
        rows = []
        for rep, sub in ok.groupby("repeat"):
            S = dataset_means(sub, "gmean1", models)
            rk = average_ranks(S)
            rows.append(dict(repeat=rep, rank_of_proposed=rk[PROPOSED], best_model=rk.index[0],
                             proposed_gmean=100 * S[PROPOSED].mean()))
        lines += ["\n### Stability over the repeats (G-mean)\n", pd.DataFrame(rows).round(3).to_markdown(index=False)]
    # per-dataset table of the headline metric for the appendix
    P = dataset_means(ok, "gmean1", models)
    P.round(4).to_csv(Path(OUT) / "per_dataset_gmean1.csv")
    sel = pd.json_normalize(ok.loc[ok.model == PROPOSED, "params"].map(__import__("json").loads))
    lines.append(f"\n### Hidden-layer width selected for {PROPOSED} by the inner CV\n")
    for col in sel.columns:
        lines.append(f"* `{col}`: {sel[col].astype(str).value_counts().to_dict()}")


def noise_study(r, lines):
    ok = r[r.error == ""]
    models = [PROPOSED] + [m for m in ok.model.unique() if m != PROPOSED]
    lines.append(f"\n## Label-noise study: {ok.dataset.nunique()} datasets, training labels flipped inside the "
                 f"training folds, clean test folds\n")
    for metric in ["gmean1", "roc_auc_minority"]:
        M = (ok.groupby(["scheme", "rate", "dataset", "model"])[metric].mean().groupby(["scheme", "rate", "model"])
               .mean().unstack(["scheme", "rate"]))
        M.columns = ["clean" if s == "clean" else f"{s} {r:.0%}" for s, r in M.columns]
        lines += [f"\n### {METRIC_LABEL[metric]}, mean over datasets (%)\n", (100 * M.loc[models]).round(2).to_markdown()]
    rows = []
    for (scheme, rate), sub in ok.groupby(["scheme", "rate"]):
        S = dataset_means(sub, "gmean1", models)
        w = wilcoxon_vs(S, PROPOSED).set_index("competitor")
        rk = average_ranks(S)
        comp = [m for m in models if m not in PROPOSED_MODELS]
        rows.append(dict(condition="clean" if scheme == "clean" else f"{scheme} {rate:.0%}",
                         rank_of_proposed=round(rk[PROPOSED], 2), best=rk.index[0],
                         sig_wins_vs_competitors=int(((w.loc[comp].mean_diff > 0) & (w.loc[comp].p_holm < 0.05)).sum()),
                         sig_losses_vs_competitors=int(((w.loc[comp].mean_diff < 0) & (w.loc[comp].p_holm < 0.05)).sum()),
                         n_competitors=len(comp)))
    lines += ["\n### Per condition (G-mean; Holm over all models of the condition)\n", pd.DataFrame(rows).to_markdown(index=False)]


def application(r, lines):
    ok = r[r.error == ""]
    g = ok.groupby("model")[KEY]
    T = (100 * g.mean()).round(2).astype(str) + " +- " + (100 * g.std()).round(2).astype(str)
    T.columns = [METRIC_LABEL[c] for c in T.columns]
    lines += ["\n## Heart-failure mortality (UCI 519): mean +- SD over 10 folds, %\n",
              T.loc[g.mean()["gmean1"].sort_values(ascending=False).index].to_markdown()]


OUT = "results"


def main(root="results"):
    global OUT
    OUT = root
    root = Path(root)
    lines = [f"# Results of {PROPOSED}\n",
             f"{PROPOSED}: cost-sensitive RVFL whose ridge constant, class-cost exponent and decision threshold are "
             "selected inside the model by the exact closed-form leave-one-out G-mean, averaged over five random "
             "hidden layers; no over- or under-sampling.  The earlier granular-ball model is reported as "
             f"`{PREVIOUS}` and as the ablation `CS-LOO + granular IF`.\n",
             "Metrics (minority class = positive): G-mean = sqrt(TPR x TNR); ROC-AUC and PR-AUC are threshold-free; "
             "BAcc = (1 + TPR - FPR) / 2 (the single-threshold 'AUC' of earlier drafts).\n"]
    if (root / "all_main" / "main_results.csv").exists():
        main_study(load(root / "all_main" / "main_results.csv"), lines)
    if (root / "all_noise" / "main_results.csv").exists():
        noise_study(load(root / "all_noise" / "main_results.csv"), lines)
    if (root / "application_proposed" / "main_results.csv").exists():
        application(load(root / "application_proposed" / "main_results.csv"), lines)
    cs = root / "case_study" / "REPORT.md"
    if cs.exists():
        lines += ["\n" + cs.read_text(encoding="utf-8").replace("# ", "## ", 1)]
    gate = root / "gate" / "GATE.md"
    if gate.exists():
        lines += ["\n## Pre-registered novelty gate (reported as run; the full study was started after C3(a) failed, "
                  "with the LOO claim restricted to 'equal accuracy at much lower cost')\n",
                  gate.read_text(encoding="utf-8").replace("# ", "### ", 1)]
    if (root / "loo_study" / "REPORT.md").exists():
        lines += ["\n" + (root / "loo_study" / "REPORT.md").read_text(encoding="utf-8").replace("# ", "## ", 1)]
    (root / "PAPER_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
