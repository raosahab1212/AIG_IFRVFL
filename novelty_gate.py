"""
Pre-registered novelty gate of CS-LOO-RVFL.  The full 5 x 10-fold study is run only if every criterion holds.

    python novelty_gate.py <main_results.csv> <loo_study.csv> [out dir]     # writes GATE.md and gate.json

The criteria were fixed before the gate run (commit history of this file) and are evaluated on the first repeat
of the outer 10-fold CV (identical folds to repeat 0 of the full study) and on the LOO study.  Statistics are
per-dataset means; Wilcoxon signed-rank tests (two-sided, zero_method="zsplit") with Holm correction inside the
stated family; alpha = 0.05; primary metric G-mean = sqrt(TPR x TNR) with the minority class as positive.

C1  Beats the recent RVFL methods: CS-LOO-RVFL is significantly better than GB-RVFL (Pattern Recognit. 2025)
    and GE-IFRVFL-CIL (IEEE TNNLS 2024) on G-mean (Holm over the competing models).
C2  State-of-the-art level without resampling: CS-LOO-RVFL has the best average G-mean rank among itself and
    the competing models (ablations excluded), and
    it is not significantly worse than any competing model (incl. SMOTE, under-sampling ensembles and
    class-balanced boosting) on G-mean or on ROC-AUC (Holm over the competing models, per metric).
C3  The new ingredient matters (LOO study, single networks, same grid): exact-LOO selection is
    (a) significantly better than 3-fold CV selection on test G-mean,
    (b) not significantly worse than 10-fold CV selection, and
    (c) at least 5 times faster than 10-fold CV selection (mean selection time).
M   Mathematical claims hold numerically: the unit tests of the exact LOO identity (Proposition 1) and of the
    eigen-path (Proposition 2) pass (checked by the workflow before this script runs; pass --tests-passed).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from experiment_utils import average_ranks, dataset_means, wilcoxon_vs

PROPOSED = "CS-LOO-RVFL"
RECENT = ["GB-RVFL", "GE-IFRVFL-CIL"]
ALPHA = 0.05


def competing(models):
    return [m for m in models if not (m == PROPOSED or m.startswith("CS-LOO"))]


def evaluate_gate(main_csv, loo_csv, tests_passed):
    r = pd.read_csv(main_csv)
    r["error"] = r["error"].fillna("")
    ok = r[(r.error == "") & (r["repeat"] == 0)]
    models = [PROPOSED] + [m for m in ok.model.unique() if m != PROPOSED]
    comp = competing(models)
    res, lines = {}, []

    S_g = dataset_means(ok, "gmean1", [PROPOSED] + comp)
    S_a = dataset_means(ok, "roc_auc_minority", [PROPOSED] + comp)
    W_g = wilcoxon_vs(S_g, PROPOSED).set_index("competitor")
    W_a = wilcoxon_vs(S_a, PROPOSED).set_index("competitor")
    n_ds = len(S_g)

    c1 = {m: bool(m in W_g.index and W_g.loc[m, "mean_diff"] > 0 and W_g.loc[m, "p_holm"] < ALPHA) for m in RECENT}
    res["C1"] = all(c1.values())
    ranks = average_ranks(S_g)                     # proposed model and its competitors (ablations excluded)
    worse_g = [m for m in comp if W_g.loc[m, "mean_diff"] < 0 and W_g.loc[m, "p_holm"] < ALPHA]
    worse_a = [m for m in comp if W_a.loc[m, "mean_diff"] < 0 and W_a.loc[m, "p_holm"] < ALPHA]
    res["C2"] = bool(ranks.index[0] == PROPOSED and not worse_g and not worse_a)

    L = pd.read_csv(loo_csv)
    D = L.groupby(["dataset", "method"])[["gmean1", "select_time"]].mean().reset_index()
    P = D.pivot(index="dataset", columns="method", values="gmean1").dropna(
        subset=["LOO selection", "3-fold CV selection", "10-fold CV selection"])
    Tm = D.pivot(index="dataset", columns="method", values="select_time")

    def test(a, b):
        d = P[a] - P[b]
        p = wilcoxon(P[a], P[b], zero_method="zsplit").pvalue if (d.abs() > 1e-12).any() else 1.0
        return float(d.mean()), float(p), int((d > 1e-12).sum()), int((d < -1e-12).sum())

    d3, p3, w3, l3 = test("LOO selection", "3-fold CV selection")
    d10, p10, w10, l10 = test("LOO selection", "10-fold CV selection")
    speed = float(Tm["10-fold CV selection"].mean() / Tm["LOO selection"].mean())
    c3 = {"a": d3 > 0 and p3 < ALPHA, "b": not (d10 < 0 and p10 < ALPHA), "c": speed >= 5.0}
    res["C3"] = all(c3.values())
    res["M"] = bool(tests_passed)
    res["pass"] = all(res[k] for k in ("C1", "C2", "C3", "M"))

    fmt = lambda W, m: (f"{100 * W.loc[m, 'mean_diff']:+.2f} pp, {int(W.loc[m, 'wins'])}/{int(W.loc[m, 'ties'])}/"
                        f"{int(W.loc[m, 'losses'])}, p_Holm = {W.loc[m, 'p_holm']:.3g}")
    yes = lambda b: "PASS" if b else "FAIL"
    lines += [f"# Novelty gate of {PROPOSED}: **{yes(res['pass'])}**\n",
              f"Repeat 0 of the outer 10-fold CV, {n_ds} datasets, {len(models)} models; LOO study on "
              f"{P.shape[0]} datasets.  Criteria pre-registered in `novelty_gate.py`.\n",
              f"## C1 beats the recent RVFL methods (G-mean): {yes(res['C1'])}\n"]
    lines += [f"* vs {m}: {fmt(W_g, m)} -> {yes(c1[m])}" for m in RECENT]
    lines += [f"\n## C2 state-of-the-art level without resampling: {yes(res['C2'])}\n",
              f"* best average G-mean rank: {ranks.index[0]} ({ranks.iloc[0]:.2f}); {PROPOSED}: {ranks[PROPOSED]:.2f}",
              f"* competitors significantly better on G-mean: {worse_g or 'none'}",
              f"* competitors significantly better on ROC-AUC: {worse_a or 'none'}",
              "\n| competitor | G-mean | ROC-AUC |", "|---|---|---|"]
    lines += [f"| {m} | {fmt(W_g, m)} | {fmt(W_a, m)} |" for m in W_g.sort_values("p_holm").index]
    lines += [f"\n## C3 the exact-LOO selection matters: {yes(res['C3'])}\n",
              f"* (a) LOO vs 3-fold CV selection: {100 * d3:+.2f} pp, wins/losses {w3}/{l3}, p = {p3:.3g} -> {yes(c3['a'])}",
              f"* (b) LOO vs 10-fold CV selection: {100 * d10:+.2f} pp, wins/losses {w10}/{l10}, p = {p10:.3g} -> {yes(c3['b'])}",
              f"* (c) speed-up over 10-fold CV selection: {speed:.1f}x -> {yes(c3['c'])}",
              f"\n## M mathematical claims verified numerically (unit tests): {yes(res['M'])}\n"]
    if not res["pass"]:
        lines.append("\n**The full study is not started.**  Failed: "
                     + ", ".join(k for k in ("C1", "C2", "C3", "M") if not res[k]))
    detail = dict(res, C1_detail=c1, C3_detail=c3, speedup=speed, n_datasets=n_ds,
                  rank_proposed=float(ranks[PROPOSED]), best_rank_model=ranks.index[0])
    return res, detail, "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("main_csv")
    ap.add_argument("loo_csv")
    ap.add_argument("out", nargs="?", default="results/gate")
    ap.add_argument("--tests-passed", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res, detail, text = evaluate_gate(a.main_csv, a.loo_csv, a.tests_passed)
    (out / "GATE.md").write_text(text, encoding="utf-8")
    (out / "gate.json").write_text(json.dumps(detail, indent=2, default=str), encoding="utf-8")
    print(text)
    print(f"pass={'true' if res['pass'] else 'false'}")


if __name__ == "__main__":
    main()
