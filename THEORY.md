# CS-LOO-RVFL: mathematical results

This note states the results the paper relies on, with proofs, and says which of them are known and which are
new. Every identity is checked numerically by `test_aig_ifrvfl.py` (gate criterion **M**). Each empirical
consequence is measured by `run_loo_study.py` (criterion **C3**) and by the main study (criteria **C1**, **C2**).

## Setting

Training data $\{(x_i, y_i)\}_{i=1}^N$, $y_i \in \{1,\dots,C\}$, class sizes $N_c$, priors $\pi_c = N_c/N$.
The RVFL feature vector is $h_i = [x_i;\ \phi(W^\top x_i + b);\ 1] \in \mathbb{R}^P$ (direct links, $P_h$
random enhancement nodes, intercept); $H \in \mathbb{R}^{N\times P}$ stacks the $h_i^\top$, $T \in \{0,1\}^{N\times C}$
the one-hot targets. Class-cost weights are $w_i = R_{y_i}^{\alpha}/\bar w$ with $R_c = N_{\max}/N_c$ and
$\bar w$ the mean (normalisation, which only rescales $\lambda$). $W = \operatorname{diag}(w)$, $G = H^\top W H$.
The output layer solves

$$B(\lambda) = \arg\min_B\ \tfrac12\|B\|_F^2 + \tfrac{\lambda}{2}\sum_i w_i\|h_i^\top B - t_i^\top\|^2
= (I + \lambda G)^{-1}\lambda H^\top W T, \qquad F(\lambda) = H B(\lambda).$$

Let $A(\lambda) = I + \lambda G \succ 0$ and $h_{ii}(\lambda) = \lambda w_i\, h_i^\top A(\lambda)^{-1} h_i$.

---

## Proposition 1 (exact weighted leave-one-out). *Known in form (PRESS; Allen 1974; Cawley & Talbot 2003/2004 for weighted LS-SVMs). Restated here for the class-weighted RVFL with an intercept.*

Let $B_{(-i)}$ be the minimiser with the $i$-th term removed and the other weights unchanged. Then
$0 \le h_{ii} < 1$ and
$$ f_{(-i)}(x_i) \;=\; h_i^\top B_{(-i)} \;=\; \frac{f_i - h_{ii}\, t_i}{1 - h_{ii}}, \qquad f_i = h_i^\top B(\lambda). $$

*Proof.* $A_{(-i)} = A - \lambda w_i h_i h_i^\top$ and $c_{(-i)} = c - \lambda w_i h_i t_i^\top$ with
$c = \lambda H^\top W T$. Because $A \succeq I + \lambda w_i h_i h_i^\top$, we have
$h_{ii} = \lambda w_i h_i^\top A^{-1}h_i < 1$, so $A_{(-i)}$ is invertible. Sherman–Morrison gives
$h_i^\top A_{(-i)}^{-1} = h_i^\top A^{-1}/(1-h_{ii})$. Hence
$h_i^\top B_{(-i)} = \big(h_i^\top A^{-1}c - \lambda w_i h_i^\top A^{-1}h_i\, t_i^\top\big)/(1-h_{ii}) = (f_i - h_{ii} t_i)/(1-h_{ii})$. $\square$

*Consequence.* The $N$ leave-one-out predictions cost one factorisation of $A$ plus $O(NP^2)$, instead of $N$
refits. The weights are held fixed, which is the standard convention; the class-cost weights depend on the class
sizes, which change by one sample, a negligible $O(1/N_c)$ effect.

## Proposition 2 (exact LOO along the whole regularisation path from one eigendecomposition). *Known for the unweighted regularised ELM (SVD-based fast LOO, e.g. the efficient LOO-CV regularised ELM, Neurocomputing 2016); extended here to class-weighted RVFL with direct links and intercept, and to a joint (λ, α) grid.*

Let $G = V\operatorname{diag}(s)V^\top$ with $s_k \ge 0$, put $U = HV$ and $d_k(\lambda) = \lambda/(1+\lambda s_k)$.
Then, for every $\lambda > 0$,
$$ F(\lambda) = U \operatorname{diag}(d(\lambda))\, V^\top H^\top W T, \qquad
h_{ii}(\lambda) = w_i \sum_{k=1}^P U_{ik}^2\, d_k(\lambda). $$
So after an $O(NP^2 + P^3)$ preprocessing step, the exact LOO outputs (Proposition 1) for each further $\lambda$ cost
$O(NP + PC)$. A grid of $L$ values of $\lambda$ and $A$ class-cost exponents costs
$O\big(A(NP^2 + P^3) + AL(NP + PC)\big)$. Refactorising per $\lambda$ costs $O(AL(NP^2 + P^3))$, and $k$-fold
cross-validation costs $O(kAL(NP^2 + P^3))$.

*Proof.* $A(\lambda)^{-1} = V\operatorname{diag}\big(1/(1+\lambda s)\big)V^\top$, so
$B(\lambda) = V\operatorname{diag}(d)V^\top H^\top W T$ and
$h_{ii} = \lambda w_i\,(Vh_i)^\top\!\operatorname{diag}(1/(1+\lambda s))(V h_i)$ with $V^\top h_i = U_{i\cdot}^\top$. $\square$

*Remarks.* (i) Every $d_k$ increases in $\lambda$, so $h_{ii}(\lambda)$ increases monotonically. The effective
degrees of freedom $\mathrm{df}(\lambda) = \sum_i h_{ii}(\lambda)$ increase from 0 to $\operatorname{rank}(G)$, which
gives the path a direct complexity interpretation. (ii) The class-cost exponent changes $W$ and therefore $G$,
which is why one eigendecomposition is needed per value of $\alpha$. (iii) A unit test checks the identity against
Cholesky refits at $\lambda \in \{10^{-3},\dots,10^{3}\}$ (`test_eigen_path_equals_cholesky_loo`).

## Proposition 3 (what the class-cost exponent targets). *Classical cost-sensitive learning (e.g. Elkan 2001), specialised to the weighted least-squares RVFL objective.*

In the population limit with an unrestricted output function, the minimiser of
$\mathbb{E}\big[R_Y^{\alpha}\|f(X) - e_Y\|^2\big]$ is
$$ f^\star_c(x) = \frac{\pi_c^{-\alpha}\, p(c\mid x)}{\sum_k \pi_k^{-\alpha}\, p(k\mid x)}. $$
For $\alpha = 1$, $\arg\max_c f^\star_c(x) = \arg\max_c p(x\mid c)$. This is the Bayes rule under equal priors,
which maximises the balanced accuracy $\mathrm{BAcc} = \frac1C\sum_c \Pr(\hat y = c\mid Y = c)$; for $C = 2$ that is
$(1 + \mathrm{TPR} - \mathrm{FPR})/2$, the single-threshold "AUC" used in this literature. For $\alpha = 0$ the rule is
the ordinary Bayes rule, and for $\alpha > 1$ it over-corrects toward the minority class.

*Proof.* Conditioning on $X = x$, minimise $\sum_c R_c^{\alpha} p(c\mid x)\|f - e_c\|^2$ over $f \in \mathbb{R}^C$.
The minimiser is the weighted mean $f = \sum_c R_c^{\alpha}p(c\mid x)e_c / \sum_c R_c^{\alpha}p(c\mid x)$, and
$R_c^{\alpha} \propto \pi_c^{-\alpha}$. Since $p(c\mid x)/\pi_c \propto p(x\mid c)$, the case $\alpha = 1$ follows. Then
$\mathrm{BAcc} = \frac1C\sum_c\int \mathbb{1}[\hat y(x) = c]\,p(x\mid c)\,dx$ is maximised pointwise by
$\hat y(x) = \arg\max_c p(x\mid c)$. $\square$

*Why α and the threshold are still selected.* A finite-width RVFL with a ridge penalty does not reach
$f^\star$: it is misspecified, shrunk toward zero, and the shrinkage acts unevenly on the two classes. The best
effective cost therefore differs from $\alpha = 1$. CS-LOO-RVFL selects $\alpha \in \{0.5, 1, 2\}$ and the decision
offset by the exact LOO G-mean, which corrects that residual imbalance from the training data alone, without
resampling. The ablations `CS-LOO - cost selection` ($\alpha = 1$ fixed) and `CS-LOO - class cost` ($\alpha = 0$,
threshold only) measure how much each step contributes.

*Relation of the metrics.* For binary problems,
$\mathrm{G\text{-}mean} = \sqrt{\mathrm{TPR}\cdot\mathrm{TNR}} \le (\mathrm{TPR}+\mathrm{TNR})/2 = \mathrm{BAcc}$
(AM–GM), with equality if and only if $\mathrm{TPR} = \mathrm{TNR}$. Selecting by G-mean therefore prefers, among
rules with equal BAcc, the one with equal class-wise error rates.

## Proposition 4 (exact G-mean-optimal threshold in O(N log N)). *Elementary; stated for completeness.*

For LOO minority scores $s_i = f_{(-i),\min} - \max_{c\neq\min} f_{(-i),c}$ and the rule "minority iff $s > \tau$",
the pooled G-mean $g(\tau)$ is piecewise constant in $\tau$ and changes only at the observed scores. Sorting the
scores once and scanning the $N+1$ cuts with cumulative counts finds a global maximiser. Taking the midpoint
between adjacent distinct scores gives a cut that is strictly inside the optimal interval
(`AIGIFRVFL._best_gmean_cut`, tested in `test_best_gmean_cut_is_optimal`).

## Proposition 5 (why LOO selection is more reliable than k-fold selection with few minority samples). *The pooled-criterion and Jensen arguments are, to our knowledge, new in the imbalanced RVFL/ELM literature.*

Let $D$ be the training set and $\Pi$ a random $k$-fold partition.

**(a) No partition variance.** For any criterion estimate $\hat Q_k(D,\Pi)$, the law of total variance gives
$$\operatorname{Var}\hat Q_k = \operatorname{Var}_D\,\mathbb{E}_\Pi[\hat Q_k\mid D] + \mathbb{E}_D\operatorname{Var}_\Pi[\hat Q_k\mid D].$$
The second term, caused only by the random split, is non-negative. The LOO partition is unique, so this term is
zero for LOO. With $n_+$ minority samples each fold holds $\lfloor n_+/k\rfloor$ or $\lceil n_+/k\rceil$ of them, so
for $n_+ \lesssim 30$ (true for most benchmark datasets here) the per-fold minority recall takes only a handful of
values and the partition term is large.

**(b) Pooled versus fold-averaged G-mean (Jensen).** Standard tooling averages per-fold G-means,
$\bar g_k = \frac1k\sum_j \sqrt{\mathrm{TPR}_j\mathrm{TNR}_j}$. Because $(a,b)\mapsto\sqrt{ab}$ is concave on
$\mathbb{R}_+^2$, Jensen's inequality gives
$$\bar g_k \;\le\; \sqrt{\overline{\mathrm{TPR}}\;\overline{\mathrm{TNR}}},$$
where the right side approximates the pooled G-mean that CS-LOO computes over all $N$ LOO predictions. The gap
grows with the spread of the per-fold recalls, i.e. as $n_+/k$ shrinks. A fold with a single missed minority
sample contributes $0$, whatever the other folds do. Because the gap depends on the hyper-parameter (smoother
models have less recall spread), fold-averaging distorts the ranking of candidate settings rather than only
shifting it. The LOO criterion is pooled and avoids this.

**(c) Data use.** Each LOO surrogate is trained on $N-1$ samples, including $n_+ - 1$ (or all $n_+$) minority
samples. The $k$-fold surrogates use $(1-1/k)N$ samples and drop $n_+/k$ minority samples from training. With
$n_+ = 9$ and $k = 3$, that is a third of the minority evidence.

*Empirical check.* `run_loo_study.py` compares, on the same grid, the test G-mean after LOO, 3-fold and 10-fold
selection with the per-dataset oracle. Gate criterion C3 requires LOO to be significantly better than 3-fold
selection, not significantly worse than 10-fold selection, and at least 5 times faster than 10-fold selection.

**Empirical status (pre-registered gate, GitHub run 47511951101, 49 datasets).** On test G-mean, LOO selection
was ahead of 3-fold CV selection by +0.88 pp (26 wins, 20 losses, p = 0.21) and of 10-fold CV selection by
+0.70 pp (27/18, p = 0.17). Neither difference is significant, so criterion C3(a) **failed**. LOO selection was
**84x faster** than 10-fold CV selection (0.06 s vs 4.9 s per selection) and its regret to the per-dataset oracle
was the smallest (2.4 pp vs 3.3 / 3.2 pp). Propositions 5(a)–(c) therefore show up as a consistent but small
accuracy advantage that is *not* statistically established. The supported empirical claim is
**equal-or-better selection quality at about two orders of magnitude lower cost**, and the paper states it that way.
After seeing this result the authors chose to run the full study anyway. This post-hoc decision and the failed
C3(a) are reported in the paper (`manuscript/data/gate/`).

---

## What is claimed as new

1. **An imbalance-specific exact LOO criterion for RVFL networks** (supported claim: as accurate as k-fold
   selection, about 84x cheaper; the accuracy advantage is not significant). The criterion is the pooled G-mean of the
   closed-form LOO outputs, with the G-mean-optimal decision offset computed exactly from the same outputs
   (Propositions 1 and 4). It selects the ridge constant, the class-cost exponent and the threshold jointly
   inside the model, without resampling either class.
2. **The class-weighted eigen-path (Proposition 2).** All λ for a given cost come from one eigendecomposition of
   $H^\top W H$, so selecting over the whole λ × α grid costs about as much as three ridge fits. The unweighted
   version is known for regularised ELMs; the extension is straightforward, so this is a supporting result rather
   than a headline contribution.
3. **A justification for selecting the cost and the threshold (Propositions 3 and 5).** It explains why LOO
   selection should beat k-fold selection when the minority class is small, which is the regime where imbalanced
   benchmarks are hard.
4. **A seed ensemble of the self-tuned networks.** It reduces the variance of the random hidden layer; the
   ablation `CS-LOO - ensemble` measures its effect.

**Prior work the paper must cite and position against:**
- PRESS / closed-form LOO: Allen (1974); Golub, Heath & Wahba (1979); Cawley & Talbot (2003, 2004) for
  (weighted) LS-SVMs.
- PRESS-based ELM selection: OP-ELM (Miche et al., IEEE TNN 2010), TROP-ELM (Miche et al., 2011), the efficient
  LOO-CV-based regularised ELM and AR-ELM-LOO (Neurocomputing 2016).
- LOO model selection for imbalanced data: Hong, Chen & Harris (IEEE TNN 2007) select the terms of a weighted
  least-squares kernel classifier by the maximal LOO AUC; adaptive decision thresholds for ELMs on imbalanced
  multi-label data (Gao et al., Neural Processing Letters 2020).
- G-mean-driven tuning of weighted ELMs: GA-based weighted ELM (costs searched with G-mean as fitness),
  WOS-ELM, self-adaptive weighted ELM, variance-constrained weighted ELM (Neurocomputing 2020), G-mean-based ELM
  (Digital Signal Processing 2019). These search costs by metaheuristics or hold-out/CV. The difference here is
  the *exact* closed-form LOO estimate of the pooled G-mean, jointly with the threshold.
- Class-weighted ELM: Weighted ELM (Zong, Huang & Chen, Neurocomputing 2013).
- RVFL: Pao et al. (1994).
- Imbalanced RVFL: GE-IFRVFL-CIL (Ganaie et al., IEEE TNNLS 2024) and GB-RVFL (Sajid et al., Pattern Recognition 2025).
- Cost-sensitive learning: Elkan (2001).

**Honest assessment.** Each ingredient has precedents: closed-form LOO for ridge networks, class-weighted ELMs
and RVFLs, G-mean-driven cost tuning, threshold moving and seed ensembles. A literature search on 2026-12-05
(web search; no paper was read in full) found no work that combines them in this way. The contribution is a
principled combination with supporting theory (Propositions 3 and 5) and a large, fair benchmark. That is a
solid applied/methods paper, not a new learning paradigm. The novelty is in items 1–4 *together*, plus the rigorous benchmark. LOO selection of a ridge constant on its
own is not new. Before submission, run a literature search on "leave-one-out" + "imbalanced" + "extreme
learning machine / RVFL", "PRESS G-mean" and "weighted ELM LOO" to confirm that no paper already uses a pooled
LOO G-mean with joint cost and threshold selection.
