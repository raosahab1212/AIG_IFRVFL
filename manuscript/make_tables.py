"""
LaTeX tables and key numbers of the manuscript, computed from the merged results in manuscript/data/.

    python manuscript/make_tables.py        # -> manuscript/tables/*.tex and manuscript/tables/keyfacts.json

Every number in the tables comes from the per-fold results of the GitHub Actions runs (manuscript/README.md): per-dataset
means over all outer folds and repeats, average ranks, Friedman / Iman-Davenport, Nemenyi CD, Wilcoxon signed-rank
with Holm correction (experiment_utils.py, the same code as the experiment reports).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from experiment_utils import (average_ranks, dataset_means, friedman_iman_davenport, holm, nemenyi_cd,  # noqa: E402
                              wilcoxon_vs)

DATA, OUT = ROOT / "data", ROOT / "tables"
OUT.mkdir(exist_ok=True)
FACTS: dict = {}

PROPOSED = "CS-LOO-RVFL"
ABLATIONS = ["CS-LOO - ensemble", "CS-LOO - LOO selection", "CS-LOO - threshold", "CS-LOO - cost selection",
             "CS-LOO - class cost", "CS-LOO + granular IF"]
GROUPS = [
    ("Proposed model and ablations", [PROPOSED] + ABLATIONS),
    ("RVFL family", ["AIG-IFRVFL (GIF)", "CW-RVFL", "GE-IFRVFL-CIL", "GB-RVFL", "IF-RVFL", "RVFL"]),
    ("Class-balanced learners", ["CatBoost (balanced)", "Extra Trees (balanced)", "SVM-RBF (balanced)",
                                 "LR (balanced)", "AdaBoost (balanced)", "XGBoost (balanced)", "LightGBM (balanced)",
                                 "RF (balanced)"]),
    ("Resampling-based ensembles and SMOTE", ["Balanced RF", "EasyEnsemble", "RUSBoost", "SMOTE-SVM",
                                              "SMOTE-LightGBM"]),
]
NAME = {
    PROPOSED: r"\textbf{CS-LOO-RVFL (ours)}",
    "CS-LOO - ensemble": r"\quad single network (no ensemble)",
    "CS-LOO - LOO selection": r"\quad $k$-fold search instead of LOO",
    "CS-LOO - threshold": r"\quad argmax decision (no threshold)",
    "CS-LOO - cost selection": r"\quad fixed $\alpha=1$",
    "CS-LOO - class cost": r"\quad no class cost ($\alpha=0$)",
    "CS-LOO + granular IF": r"\quad + granular-ball IF weights",
    "AIG-IFRVFL (GIF)": r"AIG-IFRVFL (earlier version)",
    "CW-RVFL": r"CW-RVFL~\cite{zong2013welm}",
    "GE-IFRVFL-CIL": r"GE-IFRVFL-CIL~\cite{ganaie2024geifrvfl}",
    "GB-RVFL": r"GB-RVFL~\cite{sajid2025gbrvfl}",
    "IF-RVFL": r"IF-RVFL~\cite{ganaie2024geifrvfl}",
    "RVFL": r"RVFL~\cite{pao1994rvfl}",
    "CatBoost (balanced)": r"CatBoost~\cite{prokhorenkova2018catboost}",
    "Extra Trees (balanced)": r"Extra Trees~\cite{geurts2006et}",
    "SVM-RBF (balanced)": r"RBF-SVM~\cite{cortes1995svm}",
    "LR (balanced)": r"Logistic regression~\cite{cox1958lr}",
    "AdaBoost (balanced)": r"AdaBoost~\cite{freund1997adaboost}",
    "XGBoost (balanced)": r"XGBoost~\cite{chen2016xgboost}",
    "LightGBM (balanced)": r"LightGBM~\cite{ke2017lightgbm}",
    "RF (balanced)": r"Random forest~\cite{breiman2001rf}",
    "Balanced RF": r"Balanced RF~\cite{chen2004brf}",
    "EasyEnsemble": r"EasyEnsemble~\cite{liu2009easyensemble}",
    "RUSBoost": r"RUSBoost~\cite{seiffert2010rusboost}",
    "SMOTE-SVM": r"SMOTE + RBF-SVM~\cite{chawla2002smote}",
    "SMOTE-LightGBM": r"SMOTE + LightGBM~\cite{chawla2002smote}",
}
SHORT = {  # names without citations, for the compact tables
    PROPOSED: r"\textbf{CS-LOO-RVFL}", "CS-LOO - ensemble": "CS-LOO w/o ensemble",
    "CS-LOO - LOO selection": "CS-LOO w/o LOO selection", "CS-LOO - threshold": "CS-LOO w/o threshold",
    "CS-LOO - cost selection": r"CS-LOO, $\alpha=1$ fixed", "CS-LOO - class cost": r"CS-LOO, $\alpha=0$",
    "CS-LOO + granular IF": "CS-LOO + granular IF", "AIG-IFRVFL (GIF)": "AIG-IFRVFL", "CatBoost (balanced)": "CatBoost (bal.)",
    "Extra Trees (balanced)": "Extra Trees (bal.)", "SVM-RBF (balanced)": "RBF-SVM (bal.)", "LR (balanced)": "LR (bal.)",
    "AdaBoost (balanced)": "AdaBoost (bal.)", "XGBoost (balanced)": "XGBoost (bal.)",
    "LightGBM (balanced)": "LightGBM (bal.)", "RF (balanced)": "RF (bal.)", "SMOTE-SVM": "SMOTE-SVM",
    "SMOTE-LightGBM": "SMOTE-LightGBM",
}
METRICS = [("gmean1", "G-mean"), ("auc", "BAcc"), ("roc_auc_minority", "ROC-AUC"), ("pr_auc_minority", "PR-AUC"),
           ("f_measure", "F$_1$")]
ABLATION_TEXT = {
    "CS-LOO - ensemble": "one network instead of five",
    "CS-LOO - LOO selection": r"$\lambda,\alpha$, threshold by inner 3-fold search",
    "CS-LOO - threshold": "argmax decision; LOO selects $\\lambda,\\alpha$",
    "CS-LOO - cost selection": r"$\alpha=1$ fixed (inverse frequency)",
    "CS-LOO - class cost": r"$\alpha=0$; imbalance handled by the threshold",
    "CS-LOO + granular IF": "granular-ball IF trust weights added",
}


def short(m):
    return SHORT.get(m, m)


def display_short(m):
    """Plain model name (no citation, no bold) for small print."""
    return SHORT.get(m, m).replace(r"\textbf{", "").replace("}", "") if m != PROPOSED else "CS-LOO-RVFL"


def write(name, text):
    """Write a table; a float that would be wider than the text is scaled down to the text width (adjustbox)."""
    if "\\begin{tabular}" in text and "resizebox" not in text and "longtable" not in text:
        text = text.replace("\\begin{tabular}", "\\begin{adjustbox}{max width=\\textwidth}\n\\begin{tabular}", 1)
        text = text.replace("\\end{tabular}", "\\end{tabular}\n\\end{adjustbox}", 1)
    (OUT / name).write_text(text + "\n", encoding="utf-8")


def load(path):
    r = pd.read_csv(path)
    r["error"] = r["error"].fillna("")
    return r


def fmt_p(p):
    return "$<$0.001" if p < 1e-3 else f"{p:.3f}"


def cell_w(row, digits=2):
    star = r"$^{*}$" if row.p_holm < 0.05 else ""
    return f"{100 * row.mean_diff:+.{digits}f}{star} {{\\scriptsize({int(row.wins)}/{int(row.ties)}/{int(row.losses)})}}"


# ------------------------------------------------------------------------------------------------ main study
res = load(DATA / "all_main" / "main_results.csv.gz")
ok = res[res.error == ""]
MODELS = [m for _, g in GROUPS for m in g]
assert set(MODELS) == set(ok.model.unique()), set(ok.model.unique()) ^ set(MODELS)
COMP = [m for m in MODELS if m != PROPOSED and m not in ABLATIONS]
FACTS["main"] = dict(datasets=int(ok.dataset.nunique()), models=len(MODELS), tasks=int(len(ok)),
                     failed=int((res.error != "").sum()),
                     failed_models=res.loc[res.error != "", "model"].value_counts().to_dict(),
                     repeats=int(ok["repeat"].nunique()))

S = {m: dataset_means(ok, m, MODELS) for m, _ in METRICS}
means = pd.DataFrame({k: 100 * S[k].mean() for k, _ in METRICS})
ranks = pd.DataFrame({k: average_ranks(S[k]) for k, _ in METRICS})
times = ok.groupby("model")[["fit_time", "tune_time", "predict_time"]].mean()
times["total"] = times.fit_time + times.tune_time
FACTS["means"] = means.round(2).to_dict()
FACTS["ranks"] = ranks.round(2).to_dict()
FACTS["time_total_s"] = times.total.round(3).to_dict()
FACTS["time_fit_s"] = times.fit_time.round(4).to_dict()

best_mean = {k: means[k].max() for k, _ in METRICS}
best_rank = {k: ranks[k].min() for k, _ in METRICS}
lines = [r"\begin{table}[p]", r"\centering",
         r"\caption{Main study: mean over the 49 datasets (\%) and, in parentheses, the average rank among the 26 models "
         r"(lower is better) under 5$\times$10-fold cross-validation. Bold: best mean; underlined: best rank. "
         r"Time: mean training plus tuning time per outer fold (s). The ablations change one ingredient of "
         r"CS-LOO-RVFL (Section~\ref{sec:ablation}).}",
         r"\label{tab:main}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{l" + "r" * (len(METRICS) + 1) + "}", r"\toprule",
         "Model & " + " & ".join(lbl for _, lbl in METRICS) + r" & Time \\", r"\midrule"]
for gname, members in GROUPS:
    lines.append(rf"\multicolumn{{{len(METRICS) + 2}}}{{l}}{{\textit{{{gname}}}}} \\")
    for m in members:
        cells = []
        for k, _ in METRICS:
            mv, rv = means.loc[m, k], ranks.loc[m, k]
            ms = f"{mv:.2f}" if abs(mv - best_mean[k]) > 1e-9 else rf"\textbf{{{mv:.2f}}}"
            rs = f"{rv:.2f}" if abs(rv - best_rank[k]) > 1e-9 else rf"\underline{{{rv:.2f}}}"
            cells.append(f"{ms} ({rs})")
        lines.append(f"{NAME[m]} & " + " & ".join(cells) + f" & {times.total[m]:.2f} \\\\")
    lines.append(r"\midrule" if gname != GROUPS[-1][0] else r"\bottomrule")
lines += [r"\end{tabular}", r"\end{table}"]
write("tab_main.tex", "\n".join(lines))

# Friedman / Iman-Davenport / Nemenyi
rows = []
for k, lbl in METRICS:
    fr = friedman_iman_davenport(S[k])
    cd = nemenyi_cd(S[k].shape[1], S[k].shape[0])
    best = average_ranks(S[k]).index[0]
    rows.append((lbl, fr, cd, best))
    FACTS.setdefault("friedman", {})[k] = dict(chi2=round(fr["chi2"], 2), F=round(fr["F_ID"], 2), p=fr["p_ID"],
                                               CD=round(cd, 3), best=best)
lines = [r"\begin{table}[t]", r"\centering",
         r"\caption{Friedman and Iman--Davenport tests over the 49 datasets and 26 models, with the Nemenyi critical "
         r"difference (CD, $\alpha=0.05$) and the model with the best average rank.}",
         r"\label{tab:friedman}", r"\small", r"\begin{tabular}{lrrrrl}", r"\toprule",
         r"Metric & $\chi^2_F$ & $F_F$ & $p$ & CD & Best average rank \\", r"\midrule"]
for lbl, fr, cd, best in rows:
    lines.append(f"{lbl} & {fr['chi2']:.1f} & {fr['F_ID']:.2f} & {fr['p_ID']:.1e} & {cd:.2f} & {short(best)} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("tab_friedman.tex", "\n".join(lines))

# Wilcoxon vs competitors
W = {k: wilcoxon_vs(dataset_means(ok, k, [PROPOSED] + COMP), PROPOSED).set_index("competitor") for k, _ in METRICS}
order = W["gmean1"].sort_values("mean_diff", ascending=False).index
FACTS["wilcoxon_competitors"] = {k: W[k][["mean_diff", "wins", "ties", "losses", "p_holm"]].round(5).to_dict("index")
                                 for k, _ in METRICS}
sig_worse = {k: [m for m in COMP if W[k].loc[m, "mean_diff"] < 0 and W[k].loc[m, "p_holm"] < 0.05] for k, _ in METRICS}
sig_better = {k: [m for m in COMP if W[k].loc[m, "mean_diff"] > 0 and W[k].loc[m, "p_holm"] < 0.05] for k, _ in METRICS}
FACTS["sig_worse_than_competitor"] = sig_worse
FACTS["sig_better_than_competitor"] = {k: len(v) for k, v in sig_better.items()}
lines = [r"\begin{table}[p]", r"\centering",
         r"\caption{CS-LOO-RVFL against each competing model over the 49 datasets: mean difference in percentage points "
         r"(CS-LOO-RVFL minus competitor) and, in parentheses, wins/ties/losses. $^{*}$: significant after Holm "
         r"correction over the 19 competitors (two-sided Wilcoxon signed-rank test, $\alpha=0.05$).}",
         r"\label{tab:wilcoxon}", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\textwidth}{!}{%",
         r"\begin{tabular}{l" + "r" * len(METRICS) + "}", r"\toprule",
         "Competitor & " + " & ".join(lbl for _, lbl in METRICS) + r" \\", r"\midrule"]
for m in order:
    lines.append(f"{short(m)} & " + " & ".join(cell_w(W[k].loc[m]) for k, _ in METRICS) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
write("tab_wilcoxon.tex", "\n".join(lines))

# ablations
WA = {k: wilcoxon_vs(dataset_means(ok, k, [PROPOSED] + ABLATIONS), PROPOSED).set_index("competitor") for k, _ in METRICS}
FACTS["wilcoxon_ablations"] = {k: WA[k][["mean_diff", "wins", "ties", "losses", "p_holm"]].round(5).to_dict("index")
                               for k, _ in METRICS}
lines = [r"\begin{table}[t]", r"\centering",
         r"\caption{Ablations: CS-LOO-RVFL minus the variant with one ingredient changed (percentage points; positive: "
         r"the ingredient helps), wins/ties/losses over the 49 datasets. $^{*}$: significant after Holm correction "
         r"over the six ablations (Wilcoxon, $\alpha=0.05$).}",
         r"\label{tab:ablation}", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\textwidth}{!}{%",
         r"\begin{tabular}{l" + "r" * len(METRICS) + "}", r"\toprule",
         "Variant & " + " & ".join(lbl for _, lbl in METRICS) + r" \\", r"\midrule"]
for m in ABLATIONS:
    lines.append(f"{ABLATION_TEXT[m]} & " + " & ".join(cell_w(WA[k].loc[m]) for k, _ in METRICS) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
write("tab_ablation.tex", "\n".join(lines))

# per-dataset G-mean (appendix)
KEY = [PROPOSED, "CatBoost (balanced)", "Balanced RF", "EasyEnsemble", "SMOTE-SVM", "CW-RVFL", "GE-IFRVFL-CIL",
       "GB-RVFL"]
info = pd.read_csv(DATA / "all_main" / "datasets.csv").set_index("dataset")
P = 100 * dataset_means(ok, "gmean1", KEY)
P = P.loc[info.sort_values("IR").index.intersection(P.index)]
ABBR = {PROPOSED: "CS-LOO", "CatBoost (balanced)": "CatB.", "Balanced RF": "BRF", "EasyEnsemble": "EasyE.",
        "SMOTE-SVM": "SM-SVM", "CW-RVFL": "CW-RVFL", "GE-IFRVFL-CIL": "GE-IF", "GB-RVFL": "GB-RVFL"}
lines = [r"\begin{landscape}", r"\begin{footnotesize}", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{longtable}{lr" + "r" * len(KEY) + "}",
         r"\caption{G-mean (\%) per dataset, mean over 5$\times$10 folds, for CS-LOO-RVFL and seven competitors (CatB.: "
         r"CatBoost with class weights; BRF: balanced random forest; EasyE.: EasyEnsemble; SM-SVM: SMOTE + RBF-SVM; "
         r"GE-IF: GE-IFRVFL-CIL); datasets sorted by imbalance ratio (IR). Bold: best in the row.}\label{tab:perdataset}\\",
         r"\toprule", "Dataset & IR & " + " & ".join(ABBR[m] for m in KEY)
         + r" \\", r"\midrule", r"\endfirsthead",
         r"\toprule", "Dataset & IR & " + " & ".join(ABBR[m] for m in KEY)
         + r" \\", r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
for ds, row in P.iterrows():
    b = row.max()
    cells = [rf"\textbf{{{v:.2f}}}" if abs(v - b) < 1e-9 else f"{v:.2f}" for v in row.values]
    lines.append(ds.replace("_", r"\_") + f" & {info.loc[ds, 'IR']:.2f} & " + " & ".join(cells) + r" \\")
lines += [r"\midrule", "Mean & & " + " & ".join(f"{v:.2f}" for v in P.mean().values) + r" \\",
          r"\end{longtable}", r"\end{footnotesize}", r"\end{landscape}"]
write("tab_perdataset.tex", "\n".join(lines))
FACTS["per_dataset_best_counts"] = (P.eq(P.max(axis=1), axis=0)).sum().to_dict()

# ------------------------------------------------------------------------------------------------ datasets
sys.path.insert(0, str(ROOT.parent))
from download_extra import KEEL_EXTRA  # noqa: E402
extra_keel = {n for v in KEEL_EXTRA.values() for n in v}
uci = {"satimage", "optical_digits", "ozone_level", "car_eval_4", "wine_quality"}
info = info.sort_values("IR")
src = {d: ("UCI" if d in uci else "KEEL$^{+}$" if d in extra_keel else "KEEL") for d in info.index}
rows = [f"{d.replace('_', chr(92) + '_')} & {int(r.N)} & {int(r.d)} & {int(r.n_minority)} & {r.IR:.2f} & {src[d]}"
        for d, r in info.iterrows()]
half = (len(rows) + 1) // 2
left, right = rows[:half], rows[half:] + [" & & & & & "]
lines = [r"\begin{table}[p]", r"\centering",
         r"\caption{The 49 benchmark datasets, sorted by imbalance ratio (IR $=N_{\max}/N_{\min}$). $N$: samples; $d$: "
         r"features after one-hot encoding; $N_{\min}$: minority samples. KEEL: the 34 datasets of the earlier study; "
         r"KEEL$^{+}$: 10 larger or more imbalanced KEEL datasets; UCI: binarised as in the imbalanced-learn "
         r"benchmark~\cite{lemaitre2017imblearn}.}",
         r"\label{tab:datasets}", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
         r"\begin{tabular}{lrrrrl@{\hspace{10pt}}lrrrrl}", r"\toprule",
         r"Dataset & $N$ & $d$ & $N_{\min}$ & IR & Source & Dataset & $N$ & $d$ & $N_{\min}$ & IR & Source \\",
         r"\midrule"]
lines += [f"{a} & {b} \\\\" for a, b in zip(left, right)]
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("tab_datasets.tex", "\n".join(lines))
FACTS["datasets"] = dict(N_min=int(info.N.min()), N_max=int(info.N.max()), IR_min=float(info.IR.min()),
                         IR_max=float(info.IR.max()), d_min=int(info.d.min()), d_max=int(info.d.max()),
                         nmin_min=int(info.n_minority.min()), nmin_max=int(info.n_minority.max()),
                         n_ir_gt9=int((info.IR > 9).sum()), n_nmin_le30=int((info.n_minority <= 30).sum()),
                         sources={s: list(src.values()).count(s) for s in set(src.values())})

# ------------------------------------------------------------------------------------------------ LOO study
L = pd.read_csv(DATA / "loo_study" / "loo_study.csv")
D = L.groupby(["dataset", "method"])[["gmean1", "roc_auc_minority", "select_time"]].mean().reset_index()
fixed = D[D.method.str.startswith("fixed")]
oracle = fixed.loc[fixed.groupby("dataset").gmean1.idxmax()].set_index("dataset")
default = D[D.method == "fixed lam=0.1 alpha=1"].set_index("dataset")
sel_rows = []
for meth in ["LOO selection", "3-fold CV selection", "10-fold CV selection"]:
    M = D[D.method == meth].set_index("dataset")
    reg = 100 * (oracle.gmean1 - M.gmean1)
    sel_rows.append((meth, 100 * M.gmean1.mean(), 100 * M.roc_auc_minority.mean(), reg.mean(), reg.median(),
                     M.select_time.mean()))
FACTS["loo_study"] = {r[0]: dict(gmean=round(r[1], 2), roc=round(r[2], 2), regret=round(r[3], 2),
                                 median_regret=round(r[4], 2), time=round(r[5], 4)) for r in sel_rows}
FACTS["loo_study"]["oracle_gmean"] = round(100 * oracle.gmean1.mean(), 2)
FACTS["loo_study"]["default_gmean"] = round(100 * default.gmean1.mean(), 2)
Lw = D[D.method == "LOO selection"].set_index("dataset").gmean1
from scipy.stats import wilcoxon  # noqa: E402
tests = {}
for meth in ["3-fold CV selection", "10-fold CV selection"]:
    C = D[D.method == meth].set_index("dataset").gmean1
    d = (Lw - C).dropna()
    tests[meth] = dict(diff=round(100 * d.mean(), 2), wins=int((d > 1e-12).sum()), ties=int((d.abs() <= 1e-12).sum()),
                       losses=int((d < -1e-12).sum()), p=float(wilcoxon(d, zero_method="zsplit").pvalue))
FACTS["loo_tests"] = tests
t_loo = sel_rows[0][5]
lines = [r"\begin{table}[t]", r"\centering",
         r"\caption{Selection of $\lambda$ and $\alpha$ for a single network with 100 hidden units (49 datasets, 10-fold "
         r"CV; test-fold metrics, \%). Regret: G-mean of the per-dataset oracle (the fixed grid setting with the best "
         r"test G-mean) minus that of the rule. Time: mean selection time per training fold.}",
         r"\label{tab:loostudy}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrrrrr}",
         r"\toprule", r" & & & \multicolumn{2}{c}{Regret} & & \\", r"\cmidrule(lr){4-5}",
         r"Selection rule & G-mean & ROC-AUC & mean & median & Time (s) & Cost \\", r"\midrule"]
for meth, g, a, rg, md, t in sel_rows:
    lines.append(f"{meth.replace(' selection', '')} & {g:.2f} & {a:.2f} & {rg:.2f} & {md:.2f} & {t:.3f} & "
                 f"{t / t_loo:.1f}$\\times$ \\\\")
lines += [r"\midrule",
          rf"Default ($\lambda=0.1$, $\alpha=1$) & {100 * default.gmean1.mean():.2f} & "
          rf"{100 * default.roc_auc_minority.mean():.2f} & {100 * (oracle.gmean1 - default.gmean1).mean():.2f} & & & \\",
          rf"Oracle (per dataset) & {100 * oracle.gmean1.mean():.2f} & {100 * oracle.roc_auc_minority.mean():.2f} & 0 & 0 & & \\",
          r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("tab_loostudy.tex", "\n".join(lines))
E = D[D.method.str.startswith("ensemble")].copy()
E["n"] = E.method.str.extract(r"n=(\d+)").astype(int)
ES = E.groupby("n")[["gmean1", "roc_auc_minority", "select_time"]].mean()
FACTS["ensemble_size"] = (100 * ES[["gmean1", "roc_auc_minority"]]).round(2).to_dict()
FACTS["ensemble_time"] = ES.select_time.round(3).to_dict()

# ------------------------------------------------------------------------------------------------ gate
gate = json.loads((DATA / "gate" / "gate.json").read_text())
FACTS["gate"] = gate

# ------------------------------------------------------------------------------------------------ noise
NM = pd.read_csv(DATA / "all_noise" / "means_by_condition.csv")
conds = [("clean", 0.0), ("random", 0.05), ("random", 0.1), ("random", 0.2), ("minority", 0.05), ("minority", 0.1),
         ("minority", 0.2)]
noise_models = [m for m in MODELS if m in set(NM.model)]
G = NM.pivot_table(index="model", columns=["scheme", "rate"], values="gmean1").loc[noise_models]
sig = {}
for s, r in conds:
    f = DATA / "all_noise" / f"wilcoxon_gmean1_{s}_{r if s != 'clean' else 0}.csv"
    if f.exists():
        w = pd.read_csv(f).set_index("competitor")
        sig[(s, r)] = w
lines = [r"\begin{table}[t]", r"\centering",
         r"\caption{Label-noise study: mean G-mean (\%) over the 49 datasets when a fraction of the training labels is "
         r"flipped inside each training fold (random: any sample; minority: minority samples relabelled as "
         r"majority); test folds clean, 10-fold CV. Bold: best in the column. $^{\dagger}$/$^{\ddagger}$: "
         r"significantly worse/better than CS-LOO-RVFL (Wilcoxon, Holm within the condition).}",
         r"\label{tab:noise}", r"\scriptsize", r"\setlength{\tabcolsep}{3.5pt}",
         r"\begin{tabular}{lrrrrrrr}", r"\toprule",
         r" & & \multicolumn{3}{c}{Random flips} & \multicolumn{3}{c}{Minority flips} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}", r"Model & Clean & 5\% & 10\% & 20\% & 5\% & 10\% & 20\% \\",
         r"\midrule"]
colbest = {c: G[c].max() for c in G.columns}
for m in noise_models:
    cells = []
    for s, r in conds:
        v = G.loc[m, (s, r)]
        txt = f"{100 * v:.2f}"
        if abs(v - colbest[(s, r)]) < 1e-12:
            txt = rf"\textbf{{{txt}}}"
        w = sig.get((s, r))
        if w is not None and m in w.index and w.loc[m, "p_holm"] < 0.05:
            txt += r"$^{\dagger}$" if w.loc[m, "mean_diff"] > 0 else r"$^{\ddagger}$"
        cells.append(txt)
    lines.append(f"{short(m)} & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("tab_noise.tex", "\n".join(lines))
FACTS["noise_gmean"] = {f"{s}_{r}": (100 * G[(s, r)]).round(2).to_dict() for s, r in conds}
FACTS["noise_rank_of_proposed"] = {f"{s}_{r}": float((G[(s, r)].rank(ascending=False)).loc[PROPOSED]) for s, r in conds}
FACTS["noise_sig"] = {f"{s}_{r}": dict(worse=[m for m in w.index if w.loc[m, "p_holm"] < 0.05 and w.loc[m, "mean_diff"] > 0],
                                        better=[m for m in w.index if w.loc[m, "p_holm"] < 0.05 and w.loc[m, "mean_diff"] < 0])
                      for (s, r), w in sig.items()}

# ------------------------------------------------------------------------------------------------ heart failure
A = load(DATA / "application_proposed" / "main_results.csv.gz")
A = A[(A.error == "") & A.model.isin(MODELS)]
gA = A.groupby("model")
AM, AS = 100 * gA[[k for k, _ in METRICS]].mean(), 100 * gA[[k for k, _ in METRICS]].std()
orderA = AM.gmean1.sort_values(ascending=False).index
lines = [r"\begin{table}[t]", r"\centering",
         r"\caption{Heart-failure mortality (299 patients, 96 deaths, IR 2.11), all models: mean $\pm$ standard "
         r"deviation over 10 folds (\%), same protocol and competitors as the main study; sorted by G-mean.}",
         r"\label{tab:heart}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{l" + "r" * len(METRICS) + "}", r"\toprule",
         "Model & " + " & ".join(lbl for _, lbl in METRICS) + r" \\", r"\midrule"]
for m in orderA:
    lines.append(f"{short(m)} & " + " & ".join(f"{AM.loc[m, k]:.2f} $\\pm$ {AS.loc[m, k]:.2f}" for k, _ in METRICS)
                 + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("tab_heart.tex", "\n".join(lines))
FACTS["heart"] = dict(rank_gmean=int(list(orderA).index(PROPOSED) + 1), n=len(orderA),
                      top=list(orderA[:3]), gmean=AM.gmean1.round(2).to_dict(), roc=AM.roc_auc_minority.round(2).to_dict())

# ------------------------------------------------------------------------------------------------ TYLCV case study
C = load(DATA / "case_study" / "main_results.csv.gz")
C = C[C.error == ""]
cv, te = C[C.part == "cv"], C[C.part == "test"]
cvm = 100 * cv.groupby("model")[["gmean1", "roc_auc_minority"]].mean()
tem, tes = 100 * te.groupby("model")[["gmean1", "balanced_accuracy", "roc_auc_minority", "mcc"]].mean(), \
    100 * te.groupby("model")[["gmean1", "balanced_accuracy", "roc_auc_minority", "mcc"]].std()
orderC = cvm.gmean1.sort_values(ascending=False).index
lines = [r"\begin{table}[t]", r"\centering",
         r"\caption{TYLCV virulence case study, all models (450 sequence descriptors; mild strains = minority). Left: 5$\times$10-fold "
         r"CV on the training set (1,896 ORFs, IR 8.98). Right: models tuned on the training set and evaluated on the "
         r"independent, group-aware test set (474 ORFs, IR 12.54); mean $\pm$ SD over 5 seeds (\%). Sorted by CV "
         r"G-mean. Last row: best single-embedding model reported for the same test set in~\cite{bupi2026deeptylcv} "
         r"(protein-language-model embeddings, not comparable feature-for-feature).}",
         r"\label{tab:tylcv}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r" & \multicolumn{2}{c}{Training set, 5$\times$10-fold CV} & \multicolumn{4}{c}{Independent test set} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-7}",
         r"Model & G-mean & ROC-AUC & G-mean & BAcc & ROC-AUC & MCC \\", r"\midrule"]
for m in orderC:
    lines.append(f"{short(m)} & {cvm.loc[m, 'gmean1']:.2f} & {cvm.loc[m, 'roc_auc_minority']:.2f} & "
                 + " & ".join(f"{tem.loc[m, k]:.2f} $\\pm$ {tes.loc[m, k]:.2f}"
                              for k in ["gmean1", "balanced_accuracy", "roc_auc_minority", "mcc"]) + r" \\")
lines += [r"\midrule", r"PTAB embedding~\cite{bupi2026deeptylcv} & & & & 86.77 & 94.86 & 47.67 \\",
          r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("tab_tylcv.tex", "\n".join(lines))
FACTS["tylcv"] = dict(cv_rank=int(list(orderC).index(PROPOSED) + 1), n=len(orderC),
                      cv_top=list(orderC[:3]), cv=cvm.round(2).to_dict(),
                      test_rank_gmean=int(list(tem.gmean1.sort_values(ascending=False).index).index(PROPOSED) + 1),
                      test=tem.round(2).to_dict())

# ------------------------------------------------------------------------------------------------ oil spill
def corrected_t(d, n_tr, n_te):
    """Corrected resampled t-test for r x k-fold CV (Nadeau and Bengio 2003; Bouckaert and Frank 2004)."""
    d = np.asarray(d, float)
    v = d.var(ddof=1)
    if v == 0:
        return 1.0 if d.mean() == 0 else 0.0
    t = d.mean() / np.sqrt((1.0 / len(d) + n_te / n_tr) * v)
    return float(2 * stats.t.sf(abs(t), len(d) - 1))


O = load(DATA / "oil_spill" / "main_results.csv.gz")
assert (O.error == "").all() and len(O) == 26 * 50, (len(O), (O.error != "").sum())
OK_ = ["gmean1", "auc", "roc_auc_minority", "pr_auc_minority", "f_measure", "recall_minority"]
OM, OS = 100 * O.groupby("model")[OK_].mean(), 100 * O.groupby("model")[OK_].std()
orderO = OM.gmean1.sort_values(ascending=False).index
P = {k: O.pivot_table(index=["repeat", "fold"], columns="model", values=k) for k in ["gmean1", "roc_auc_minority"]}
n_tr, n_te = O.n_train.mean(), O.n_test.mean()
OCOMP = [m for m in orderO if m != PROPOSED and m not in ABLATIONS]
OT = {}
for k in ["gmean1", "roc_auc_minority"]:
    dd = {m: P[k][PROPOSED] - P[k][m] for m in OCOMP}
    ph = holm([corrected_t(dd[m], n_tr, n_te) for m in OCOMP])
    OT[k] = {m: dict(wins=int((dd[m] > 1e-12).sum()), losses=int((dd[m] < -1e-12).sum()), p_holm=float(q))
             for m, q in zip(OCOMP, ph)}
# cross-check with the comparison written by run_realworld.py from the same per-fold results
CC = pd.read_csv(DATA / "oil_spill" / "comparison_competitors.csv").set_index(["metric", "model"])
for k in OT:
    for m, r in OT[k].items():
        assert abs(CC.loc[(k, m), "p_holm"] - r["p_holm"]) < 1e-9 and CC.loc[(k, m), "wins"] == r["wins"], (k, m)
lines = [r"\begin{table}[t]", r"\centering",
         r"\caption{Oil spill detection (937 radar image regions, 49 features, 41 oil slicks, IR 21.9), all models: "
         r"mean $\pm$ standard deviation over the 50 outer folds of 5$\times$10-fold CV (\%), same protocol as the main "
         r"study; sorted by G-mean. W/L: outer folds on which CS-LOO-RVFL has a higher / lower G-mean than the model; "
         r"$^{*}$: CS-LOO-RVFL significantly better in G-mean (corrected resampled t-test~\cite{nadeau2003inference,"
         r"bouckaert2004replicability}, Holm-corrected within the 19 competitors, $\alpha=0.05$).}",
         r"\label{tab:oilspill}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{lrrrrrrr}", r"\toprule",
         r"Model & G-mean & BAcc & ROC-AUC & PR-AUC & F-measure & Recall & W/L \\", r"\midrule"]
for m in orderO:
    wl = ""
    if m in OT["gmean1"]:
        r = OT["gmean1"][m]
        wl = f"{r['wins']}/{r['losses']}" + (r"$^{*}$" if r["p_holm"] < 0.05 else "")
    lines.append(f"{short(m)} & " + " & ".join(f"{OM.loc[m, k]:.2f} $\\pm$ {OS.loc[m, k]:.2f}" for k in OK_) + f" & {wl}" + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("tab_oilspill.tex", "\n".join(lines))
FACTS["oilspill"] = dict(rank_gmean=int(list(orderO).index(PROPOSED) + 1), n=len(orderO), top=list(orderO[:5]),
                         gmean=OM.gmean1.round(2).to_dict(), roc=OM.roc_auc_minority.round(2).to_dict(),
                         prauc=OM.pr_auc_minority.round(2).to_dict(), recall=OM.recall_minority.round(2).to_dict(),
                         fmeasure=OM.f_measure.round(2).to_dict(),
                         roc_rank=int(list(OM.roc_auc_minority.sort_values(ascending=False).index).index(PROPOSED) + 1),
                         tests=OT, n_sig_gmean=sum(r["p_holm"] < 0.05 for r in OT["gmean1"].values()),
                         n_more_wins=sum(r["wins"] > r["losses"] for r in OT["gmean1"].values()))

# ------------------------------------------------------------------------------------------------ applications, RVFL family
FAMILY = [PROPOSED, "AIG-IFRVFL (GIF)", "RVFL", "CW-RVFL", "IF-RVFL", "GE-IFRVFL-CIL", "GB-RVFL"]
COLS = [("Heart failure", AM.gmean1, AM.roc_auc_minority), ("TYLCV (test set)", tem.gmean1, tem.roc_auc_minority),
        ("Oil spill", OM.gmean1, OM.roc_auc_minority)]
lines = [r"\begin{table}[t]", r"\centering",
         r"\caption{Applications: CS-LOO-RVFL and the RVFL family (\%). Heart failure: 10-fold CV; TYLCV: models "
         r"tuned on the training set and evaluated on the independent test set, mean over 5 seeds; oil spill: "
         r"5$\times$10-fold CV. The last rows give the best model among all compared models (20 for heart failure, "
         r"26 otherwise) and the rank of CS-LOO-RVFL among them; full results in Appendix~\ref{app:apps}.}",
         r"\label{tab:apps}", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{lrrrrrr}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{t}}}" for t, _, _ in COLS) + r" \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         "Model & " + " & ".join("G-mean & ROC-AUC" for _ in COLS) + r" \\", r"\midrule"]
for m in FAMILY:
    vals = []
    for _, g, r in COLS:
        bg, br = g.loc[FAMILY].max(), r.loc[FAMILY].max()
        vals += [(rf"\textbf{{{g[m]:.2f}}}" if g[m] == bg else f"{g[m]:.2f}"),
                 (rf"\textbf{{{r[m]:.2f}}}" if r[m] == br else f"{r[m]:.2f}")]
    lines.append(f"{short(m)} & " + " & ".join(vals) + r" \\")
lines.append(r"\midrule")
best_vals, best_names, ranks = [], [], []
for _, g, r in COLS:
    for ser in (g, r):
        b = ser.idxmax()
        best_vals.append(f"{ser.max():.2f}")
        best_names.append(r"{\tiny " + display_short(b) + "}")
        ranks.append(f"{int(ser.rank(ascending=False)[PROPOSED])}/{len(ser)}")
lines += ["Best of all models & " + " & ".join(best_vals) + r" \\",
          " & " + " & ".join(best_names) + r" \\",
          "Rank of CS-LOO-RVFL & " + " & ".join(ranks) + r" \\",
          r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("tab_apps.tex", "\n".join(lines))
FACTS["apps"] = {t: dict(best_gmean=g.idxmax(), best_gmean_value=round(float(g.max()), 2),
                         best_roc=r.idxmax(), best_roc_value=round(float(r.max()), 2),
                         rank_gmean=int(g.rank(ascending=False)[PROPOSED]), rank_roc=int(r.rank(ascending=False)[PROPOSED]),
                         n=len(g), family=g.loc[FAMILY].round(2).to_dict(), family_roc=r.loc[FAMILY].round(2).to_dict())
                 for t, g, r in COLS}

(OUT / "keyfacts.json").write_text(json.dumps(FACTS, indent=1, default=float), encoding="utf-8")
print("tables:", sorted(p.name for p in OUT.glob("*.tex")))
