"""
AIG-IFRVFL: Adaptive Imbalance-aware Granular-ball Intuitionistic-Fuzzy
Random Vector Functional Link network.

The training set is recursively split into granular balls with a
prevalence-balanced (rarity-calibrated) purity rule.  Every ball j yields

    mu_jc   membership      (n_jc / N_c) / sum_k (n_jk / N_k)
    nu_jc   non-membership  (1 - mu_jc)(1 - b_j)
    pi_jc   hesitation      1 - mu_jc - nu_jc

where b_j = r_j / (r_j + d_opp) is the geometric ambiguity of the ball (radius
r_j, distance d_opp to the nearest ball of another class), together with a
scale-free reliability D_j = n_j / (n_j + lambda_n) * 1 / (1 + r_j / r_ref).

The RVFL output layer is a weighted ridge regression with the closed-form
solution  Beta = (I + lam H^T Omega H)^{-1} lam H^T Omega T.  It is fitted
either on all samples (fit_on="samples", the proposed model) with weights

    omega_i = R_{y_i}^alpha * Q_{j(i)}^beta * mu_{j(i), y_i}^gamma,
    R_c = N_max / N_c,   Q_j = D_j (1 - mean_c pi_jc),

or on the ball centres (fit_on="centers").  The plain RVFL, the class-weighted
RVFL and the granular-ball RVFL are special cases (see VARIANTS).

Usage
-----
    from aig_ifrvfl import make_variant
    model = make_variant("AIG-IFRVFL (tuned)").fit(X_train, y_train)
    y_pred = model.predict(X_test)
"""
from __future__ import annotations

import warnings
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.spatial import cKDTree
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted, check_X_y, check_array

__all__ = ["Ball", "AIGIFRVFL", "SeedEnsemble", "make_variant", "make_cs_loo_rvfl", "VARIANTS", "LOO_LAMBDAS",
           "minority_score"]


# ----------------------------------------------------------------------------
# Granular ball container
# ----------------------------------------------------------------------------
@dataclass
class Ball:
    indices: np.ndarray
    center: np.ndarray
    radius: float
    counts: np.ndarray          # n_jc, length C (class-index order)
    p: np.ndarray               # p_jc = n_jc / n_j
    dominant: int               # ball class: argmax_c mu_jc (balanced) or argmax_c p_jc (raw)
    depth: int = 0
    A: float = np.nan
    tau: float = np.nan
    purity_raw: float = np.nan
    purity_bal: float = np.nan
    stop_reason: str = ""
    b: float = np.nan
    d_opp: float = np.nan
    D: float = np.nan
    pi_bar: float = np.nan
    Q: float = np.nan
    R: float = np.nan
    w_raw: float = np.nan
    w: float = np.nan

    @property
    def n(self) -> int:
        return int(self.indices.size)


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class AIGIFRVFL(ClassifierMixin, BaseEstimator):
    """AIG-IFRVFL classifier (scikit-learn compatible).

    Parameters
    ----------
    granular : bool
        True  -> adaptive granular-ball construction.
        False -> every training sample is its own ball (plain RVFL learner).
    purity : {"balanced", "raw"}
        Purity used in the split rule: prevalence-balanced max_c mu_jc, or the
        raw majority share max_c p_jc of standard granular-ball splitting.
    n_min, tau0, kappa, tau_min, tau_max :
        A ball is split while  P_j < clip(tau0 + kappa*A_j, tau_min, tau_max)
        and n_j > n_min, where A_j = sum_c p_jc R_c / max_c R_c.
        kappa = 0 gives a fixed threshold.
    n_max : int or None
        Balls with n_j > n_max are split regardless of purity (None = off).
    reliability : {"support_compactness", "density", "none"}
        Ball reliability D_j: support x compactness, the density n_j/r_j^d
        (computed in the log domain), or constant 1.
    lambda_n : float or None
        Support constant of the support term; None -> n_min.
    lambda_rho, eps_density :
        Constants of reliability="density".
    alpha, beta : float >= 0
        Exponents of the rarity and reliability factors of the weights.
    target : {"soft", "hard"}
        "soft": targets smoothed toward the ball membership mu (in proportion
        to b_j for fit_on="samples"); "hard": one-hot targets.
    normalize_weights : bool
        Divide the weights by their mean (a re-scaling of lam only).
    hidden_units, activation, lam :
        RVFL width, activation and the regularisation constant of the ridge
        objective 0.5||Beta||^2 + 0.5 lam sum_i omega_i ||h_i Beta - t_i||^2.
    standardize : bool
        z-score features with training statistics.
    kmeans_n_init : int
        Restarts of the 2-means split.
    max_depth, max_balls : int or None
        Optional safety limits on the ball tree (None = unlimited).
    random_state : int
    fit_on : {"centers", "samples"}
        Fit the RVFL on ball centres, or on all samples with ball-induced
        weights and targets.
    consistency : float >= 0
        Exponent gamma of the label-consistency factor mu_{j(i), y_i};
        only used with fit_on="samples".
    output_bias : bool
        Append a constant column (intercept) to the RVFL design matrix.
    threshold : {"argmax", "auto"}
        "argmax": predict the class with the largest output; "auto" (binary
        only): decision offset on the minority score that maximises the
        G-mean of out-of-sample training scores (exact leave-one-out for
        fit_on="samples", inner `threshold_cv`-fold CV for fit_on="centers").
    threshold_cv : int
        Inner folds for threshold="auto" with fit_on="centers".
    kmeans_impl : {"fast", "sklearn"}
        2-means used by the split: a NumPy implementation, or
        sklearn.cluster.KMeans.  Both minimise the same objective.
    membership : {"ball", "loo", "granular"}
        "ball": the sample weights use the ball-level factors only.
        "loo" (fit_on="samples"): after a first fit, each sample receives the
        membership mu_i = sigmoid(m_i / temperature) of its own label, where
        m_i is its exact leave-one-out margin (own-class minus other-class
        output); non-membership nu_i = (1 - mu_i)(1 - b_j(i)) and hesitation
        pi_i = (1 - mu_i) b_j(i) split the remaining evidence by the geometric
        ambiguity of the sample's ball, and the model is refitted with the
        weights multiplied by 1 - nu_i = mu_i + pi_i.
        "granular" (fit_on="samples"): granular intuitionistic-fuzzy layer.
        The leave-one-out memberships s_k = sigmoid(m_k / temperature) replace
        the unit counts in the rarity-calibrated ball membership,
        mu_jc = (sum_{k in j, y_k = c} s_k / N_c) / sum_c' (sum_{k in j, y_k = c'} s_k / N_c'),
        with nu_jc = (1 - mu_jc)(1 - b_j) and pi_jc = (1 - mu_jc) b_j; every
        sample's weight is multiplied by 1 - nu_{j(i), y_i} and the model is refitted.
    temperature : float > 0
        Scale of the leave-one-out margin (membership="loo" or "granular").
    hesitation : bool
        Use the ball ambiguity as hesitation (membership="loo" or "granular");
        False sets pi = 0, i.e. the weights are multiplied by the membership.
    hesitation_source : {"geometric", "entropy"}
        Ball ambiguity used as hesitation with membership="granular": the
        geometric b_j, or the normalised Shannon entropy of the ball membership
        h_j = -sum_c mu_jc log mu_jc / log C (label mixing).
    q_rung : float >= 1
        membership="granular": the ball triple is a q-rung orthopair fuzzy set,
        mu^q + nu^q + pi^q = 1 with nu^q = (1 - mu^q)(1 - b_j) and pi^q = (1 - mu^q) b_j;
        the weight factor is (1 - nu^q)^(1/q) = (mu^q + pi^q)^(1/q).  q = 1 gives the
        intuitionistic triple, q = 2 the Pythagorean and q = 3 the Fermatean one.
    trust_iterations : int >= 1
        membership="granular": number of rounds in which the leave-one-out trust is
        recomputed from the current (re-weighted) fit before the next refit; 1 is a
        single pass, larger values give a self-consistent trust.
    refurbish : bool
        membership="granular": IF label refurbishment.  The target of every sample
        keeps 1 - nu_{j(i), y_i} on its own label and moves the non-membership nu to
        the other classes (in proportion to their ball memberships), so labels the
        model does not trust are softened instead of only down-weighted.
    loo_trust : bool
        membership="granular": count each sample by its leave-one-out membership
        s_k (True) or by 1 (False; the ball membership of Definition 1).
    entropy_damping : float in [0, 1]
        Entropy-assisted weighting (membership="granular"): each weight is also
        multiplied by 1 - entropy_damping * E_i, with the Szmidt-Kacprzyk IF
        entropy E_i = (min(mu, nu) + pi) / (max(mu, nu) + pi) of the own-label
        triple of the sample's ball.  0 disables it.
    """

    def __init__(
        self,
        granular: bool = True,
        purity: str = "balanced",
        n_min: int = 10,
        n_max: Optional[int] = None,
        tau0: float = 0.60,
        kappa: float = 0.30,
        tau_min: float = 0.55,
        tau_max: float = 0.95,
        reliability: str = "support_compactness",
        lambda_n: Optional[float] = None,
        lambda_rho: float = 1.0,
        eps_density: float = 1e-12,
        alpha: float = 1.0,
        beta: float = 1.0,
        target: str = "soft",
        normalize_weights: bool = True,
        hidden_units: int = 100,
        activation: str = "tanh",
        lam: float = 1.0,
        standardize: bool = True,
        kmeans_n_init: int = 3,
        max_depth: Optional[int] = None,
        max_balls: Optional[int] = None,
        random_state: int = 0,
        fit_on: str = "centers",
        consistency: float = 0.0,
        output_bias: bool = False,
        threshold: str = "argmax",
        threshold_cv: int = 3,
        kmeans_impl: str = "fast",
        membership: str = "ball",
        temperature: float = 0.25,
        hesitation: bool = True,
        hesitation_source: str = "geometric",
        loo_trust: bool = True,
        entropy_damping: float = 0.0,
        trust_iterations: int = 1,
        refurbish: bool = False,
        q_rung: float = 1.0,
        loo_select=None,
        alpha_grid=None,
    ):
        self.granular = granular
        self.purity = purity
        self.n_min = n_min
        self.n_max = n_max
        self.tau0 = tau0
        self.kappa = kappa
        self.tau_min = tau_min
        self.tau_max = tau_max
        self.reliability = reliability
        self.lambda_n = lambda_n
        self.lambda_rho = lambda_rho
        self.eps_density = eps_density
        self.alpha = alpha
        self.beta = beta
        self.target = target
        self.normalize_weights = normalize_weights
        self.hidden_units = hidden_units
        self.activation = activation
        self.lam = lam
        self.standardize = standardize
        self.kmeans_n_init = kmeans_n_init
        self.max_depth = max_depth
        self.max_balls = max_balls
        self.random_state = random_state
        self.fit_on = fit_on
        self.consistency = consistency
        self.output_bias = output_bias
        self.threshold = threshold
        self.threshold_cv = threshold_cv
        self.kmeans_impl = kmeans_impl
        self.membership = membership
        self.temperature = temperature
        self.hesitation = hesitation
        self.hesitation_source = hesitation_source
        self.loo_trust = loo_trust
        self.entropy_damping = entropy_damping
        self.trust_iterations = trust_iterations
        self.refurbish = refurbish
        self.q_rung = q_rung
        self.loo_select = loo_select
        self.alpha_grid = alpha_grid

    # ------------------------------------------------------------------ checks
    def _validate_params(self):
        if self.kmeans_impl not in ("fast", "sklearn"):
            raise ValueError("kmeans_impl must be 'fast' or 'sklearn'")
        if self.fit_on not in ("centers", "samples"):
            raise ValueError("fit_on must be 'centers' or 'samples'")
        if self.threshold not in ("argmax", "auto"):
            raise ValueError("threshold must be 'argmax' or 'auto'")
        if self.membership not in ("ball", "loo", "granular"):
            raise ValueError("membership must be 'ball', 'loo' or 'granular'")
        if self.membership != "ball" and self.fit_on != "samples":
            raise ValueError(f"membership='{self.membership}' requires fit_on='samples'")
        if self.temperature <= 0:
            raise ValueError("temperature must be > 0")
        if self.hesitation_source not in ("geometric", "entropy"):
            raise ValueError("hesitation_source must be 'geometric' or 'entropy'")
        if not 0.0 <= self.entropy_damping <= 1.0:
            raise ValueError("entropy_damping must be in [0, 1]")
        if int(self.trust_iterations) != self.trust_iterations or self.trust_iterations < 1:
            raise ValueError("trust_iterations must be an integer >= 1")
        if self.loo_select is not None and (len(self.loo_select) == 0 or min(self.loo_select) <= 0):
            raise ValueError("loo_select must be None or a non-empty sequence of positive lam values")
        if self.alpha_grid is not None and self.loo_select is None:
            raise ValueError("alpha_grid requires loo_select")
        if self.q_rung < 1:
            raise ValueError("q_rung must be >= 1")
        if self.consistency < 0:
            raise ValueError("consistency must be >= 0")
        if self.threshold_cv < 2:
            raise ValueError("threshold_cv must be >= 2")
        if self.hidden_units < 0:
            raise ValueError("hidden_units must be >= 0")
        if self.purity not in ("balanced", "raw"):
            raise ValueError("purity must be 'balanced' or 'raw'")
        if self.reliability not in ("support_compactness", "density", "none"):
            raise ValueError("reliability must be 'support_compactness', 'density' or 'none'")
        if self.target not in ("soft", "hard"):
            raise ValueError("target must be 'soft' or 'hard'")
        if self.activation not in ("tanh", "relu", "sigmoid"):
            raise ValueError("activation must be 'tanh', 'relu' or 'sigmoid'")
        if not (0.0 < self.tau_min <= self.tau_max <= 1.0):
            raise ValueError("require 0 < tau_min <= tau_max <= 1")
        if self.kappa < 0 or self.alpha < 0 or self.beta < 0:
            raise ValueError("kappa, alpha, beta must be >= 0")
        if self.lam <= 0:
            raise ValueError("lam must be > 0")
        if self.lambda_rho <= 0:
            raise ValueError("lambda_rho must be > 0")
        if self.eps_density < 0:
            raise ValueError("eps_density must be >= 0")
        if self.n_min < 1:
            raise ValueError("n_min must be >= 1")
        if self.n_max is not None and self.n_max <= self.n_min:
            raise ValueError("n_max must be > n_min (or None)")
        lam_n = self.n_min if self.lambda_n is None else self.lambda_n
        if lam_n <= 0:
            raise ValueError("lambda_n must be > 0")
        return float(lam_n)

    # ------------------------------------------------------------ ball algebra
    def _make_ball(self, X, yi, indices, depth=0):
        indices = np.asarray(indices, dtype=int)
        Xb = X[indices]
        center = Xb.mean(axis=0)
        radius = float(np.max(np.linalg.norm(Xb - center, axis=1)))
        counts = np.bincount(yi[indices], minlength=self.n_classes_).astype(float)
        p = counts / indices.size
        return Ball(indices=indices, center=center, radius=radius, counts=counts,
                    p=p, dominant=self._dominant(p), depth=depth)

    def _dominant(self, p):
        """Ball class: argmax_c mu_jc for balanced purity, argmax_c p_jc for raw purity."""
        if self.purity == "balanced":
            return int(np.argmax(self._membership(p)))
        return int(np.argmax(p))

    def _membership(self, p):
        """mu = p*R / sum(p*R); the denominator is >= 1."""
        e = p * self.R_
        return e / e.sum()

    def _adaptive_parameters(self, ball):
        ball.A = float(ball.p @ self.R_ / self.Rmax_)                         # rarity level
        ball.tau = float(np.clip(self.tau0 + self.kappa * ball.A,
                                 self.tau_min, self.tau_max))                  # adaptive threshold
        ball.purity_raw = float(ball.p.max())
        ball.purity_bal = float(self._membership(ball.p).max())
        return ball

    def _split(self, X, ball):
        Xb = X[ball.indices]
        if np.ptp(Xb, axis=0).max() == 0.0:          # all points identical
            return None
        if self.kmeans_impl == "sklearn":
            km = KMeans(n_clusters=2, n_init=self.kmeans_n_init,
                        random_state=self.random_state)
            lab = km.fit_predict(Xb)
        else:
            lab = self._two_means(Xb)
        i0, i1 = ball.indices[lab == 0], ball.indices[lab == 1]
        if i0.size == 0 or i1.size == 0:
            return None
        return i0, i1

    def _two_means(self, Xb, max_iter=100):
        """Lloyd 2-means with k-means++ seeding and `kmeans_n_init` restarts (lowest inertia wins)."""
        n = Xb.shape[0]
        best_lab, best_inertia = None, np.inf
        for _ in range(max(1, self.kmeans_n_init)):
            c0 = Xb[self._km_rng.integers(n)]
            d0 = ((Xb - c0) ** 2).sum(1)
            c1 = Xb[self._km_rng.choice(n, p=d0 / d0.sum())]
            C = np.vstack([c0, c1])
            for _ in range(max_iter):
                D = ((Xb[:, None, :] - C[None, :, :]) ** 2).sum(-1)
                lab = np.argmin(D, axis=1)
                if lab.min() == lab.max():
                    break
                C_new = np.vstack([Xb[lab == 0].mean(0), Xb[lab == 1].mean(0)])
                if np.allclose(C_new, C, rtol=0.0, atol=1e-10):
                    break
                C = C_new
            D = ((Xb[:, None, :] - C[None, :, :]) ** 2).sum(-1)
            lab = np.argmin(D, axis=1)
            inertia = D[np.arange(n), lab].sum()
            if inertia < best_inertia and lab.min() != lab.max():
                best_lab, best_inertia = lab, inertia
        return np.zeros(n, dtype=int) if best_lab is None else best_lab

    def _granularize(self, X, yi):
        self._km_rng = np.random.default_rng(self.random_state)
        root = self._make_ball(X, yi, np.arange(len(yi)), depth=0)
        queue, final = deque([root]), []
        self.stop_counts_ = {"pure_enough": 0, "n<=n_min": 0, "unsplittable": 0,
                             "max_depth": 0, "max_balls": 0}
        self.n_size_splits_ = 0
        while queue:
            ball = self._adaptive_parameters(queue.popleft())
            P = ball.purity_bal if self.purity == "balanced" else ball.purity_raw
            too_big = self.n_max is not None and ball.n > self.n_max
            if ball.n <= self.n_min:
                ball.stop_reason = "n<=n_min"
            elif P >= ball.tau and not too_big:
                ball.stop_reason = "pure_enough"
            elif self.max_depth is not None and ball.depth >= self.max_depth:
                ball.stop_reason = "max_depth"
            elif self.max_balls is not None and len(final) + len(queue) + 2 > self.max_balls:
                ball.stop_reason = "max_balls"
            else:
                children = self._split(X, ball)
                if children is not None:
                    self.n_size_splits_ += int(P >= ball.tau)
                    for idx in children:
                        queue.append(self._make_ball(X, yi, idx, ball.depth + 1))
                    continue
                ball.stop_reason = "unsplittable"
            self.stop_counts_[ball.stop_reason] += 1
            final.append(ball)
        if self.stop_counts_["max_depth"] or self.stop_counts_["max_balls"]:
            warnings.warn("Granularization stopped by a safety limit "
                          f"{self.stop_counts_}; the purity rule is not fully satisfied.")
        return final

    def _point_balls(self, X, yi):
        onehot = np.eye(self.n_classes_)[yi]
        A = self.R_[yi] / self.Rmax_
        tau = np.clip(self.tau0 + self.kappa * A, self.tau_min, self.tau_max)
        balls = [Ball(indices=np.array([i]), center=X[i], radius=0.0, counts=onehot[i],
                      p=onehot[i], dominant=int(yi[i]), A=float(A[i]), tau=float(tau[i]),
                      purity_raw=1.0, purity_bal=1.0, stop_reason="point")
                 for i in range(len(yi))]
        self.stop_counts_ = {"point": len(balls)}
        return balls

    # ------------------------------------------------- IF + reliability layer
    def _if_reliability(self, X):
        balls, C = self.balls_, self.n_classes_
        M = len(balls)
        centers = np.vstack([b.center for b in balls])
        radii = np.array([b.radius for b in balls])
        n = np.array([b.n for b in balls], dtype=float)
        dom = np.array([b.dominant for b in balls])
        P = np.vstack([b.p for b in balls])                                    # M x C

        mu = P * self.R_[None, :]
        mu = mu / mu.sum(axis=1, keepdims=True)                                # membership

        # distance to the nearest ball of another class (+inf if none exists)
        d_opp = np.full(M, np.inf)
        for c in np.unique(dom):
            in_c = dom == c
            if in_c.all():
                continue
            dc, _ = cKDTree(centers[in_c]).query(centers[~in_c], k=1)
            d_opp[~in_c] = np.minimum(d_opp[~in_c], dc)

        # geometric ambiguity b_j in [0, 1]; 0 for point balls and without opposing balls
        b = np.zeros(M)
        ok = (radii > 0) & np.isfinite(d_opp)
        b[ok] = radii[ok] / (radii[ok] + d_opp[ok])

        nu = (1.0 - mu) * (1.0 - b)[:, None]                                  # non-membership
        pi = 1.0 - mu - nu                                                     # hesitation
        pi_bar = pi.mean(axis=1)

        if self.reliability == "support_compactness":
            pos = radii[radii > 0]
            self.r_ref_ = float(np.median(pos)) if pos.size else 1.0
            S = n / (n + self.lambda_n_)
            K = 1.0 / (1.0 + radii / self.r_ref_)
            D = S * K
        elif self.reliability == "density":
            d = X.shape[1]
            with np.errstate(divide="ignore"):
                log_rho = np.log(n) - d * np.log(radii + self.eps_density)
            D = expit(log_rho - np.log(self.lambda_rho))
            self.r_ref_ = np.nan
        else:
            D = np.ones(M)
            self.r_ref_ = np.nan

        Q = D * (1.0 - pi_bar)                                                 # ball reliability
        R_ball = P @ self.R_                                                   # ball rarity
        with np.errstate(divide="ignore", invalid="ignore"):
            w_raw = np.power(R_ball, self.alpha) * np.power(Q, self.beta)
        if not np.all(np.isfinite(w_raw)) or np.any(w_raw < 0):
            raise FloatingPointError("non-finite or negative ball weight")
        if self.normalize_weights and w_raw.mean() > 0:
            w = w_raw / w_raw.mean()
        else:
            w = w_raw.copy()

        if self.target == "soft":
            T = mu.copy()
        else:
            T = np.eye(C)[dom]

        for j, ball in enumerate(balls):
            ball.b, ball.d_opp, ball.D = float(b[j]), float(d_opp[j]), float(D[j])
            ball.pi_bar, ball.Q, ball.R = float(pi_bar[j]), float(Q[j]), float(R_ball[j])
            ball.w_raw, ball.w = float(w_raw[j]), float(w[j])
        self.ball_b_, self.ball_Q_ = b, Q

        # the IF triple must be valid: mu, nu, pi in [0, 1] and mu + nu + pi = 1
        tol = 1e-12
        assert np.allclose(mu.sum(1), 1.0, atol=1e-12)
        assert np.all((mu >= -tol) & (mu <= 1 + tol))
        assert np.all((nu >= -tol) & (nu <= 1 + tol))
        assert np.all((pi >= -tol) & (pi <= 1 + tol))
        assert np.allclose(mu + nu + pi, 1.0, atol=1e-12)
        return mu, nu, pi, T, w

    # ---------------------------------------------------------------- RVFL
    def _phi(self, A):
        if self.activation == "tanh":
            return np.tanh(A)
        if self.activation == "relu":
            return np.maximum(A, 0.0)
        return expit(A)

    def _features(self, Xs):
        Z = self._phi(Xs @ self.W_ + self.bias_[None, :])                      # random enhancement nodes
        parts = [Xs, Z, np.ones((Xs.shape[0], 1))] if self.output_bias else [Xs, Z]
        return np.hstack(parts)                                                # direct links + nodes (+ bias)

    def _sample_design(self, yi):
        """Per-sample weights and targets induced by the balls."""
        ball_of = np.empty(len(yi), dtype=int)
        for j, b in enumerate(self.balls_):
            ball_of[b.indices] = j
        Y = np.eye(self.n_classes_)[yi]
        mu_own = self.mu_[ball_of, yi]                                         # mu_{j(i), y_i}
        with np.errstate(divide="ignore", invalid="ignore"):
            w = (np.power(self.R_[yi], self.alpha)
                 * np.power(self.ball_Q_[ball_of], self.beta)
                 * np.power(mu_own, self.consistency))
        if not np.all(np.isfinite(w)) or np.any(w < 0):
            raise FloatingPointError("non-finite or negative sample weight")
        if self.normalize_weights and w.mean() > 0:
            w = w / w.mean()
        if self.target == "soft":
            s = self.ball_b_[ball_of][:, None]
            T = (1.0 - s) * Y + s * self.mu_[ball_of]
        else:
            T = Y
        self.ball_of_ = ball_of
        return w, T

    @staticmethod
    def _solve(H, w, T, lam):
        """Beta = (I + lam H^T Omega H)^{-1} lam H^T Omega T; the system matrix is SPD."""
        HtW = H.T * w[None, :]
        A = np.eye(H.shape[1]) + lam * HtW @ H
        try:
            cf = cho_factor(A, lower=True, check_finite=False)
            return cho_solve(cf, lam * HtW @ T, check_finite=False), cf
        except LinAlgError:
            return np.linalg.solve(A, lam * HtW @ T), None

    def _minority_index(self):
        return int(np.argmin(self.class_counts_))

    @staticmethod
    def _best_gmean_cut(s, pos):
        """Cut c maximising sqrt(TPR*TNR) for the rule 'positive iff s > c'."""
        order = np.argsort(-s, kind="mergesort")
        s_sorted, pos_sorted = s[order], pos[order]
        tp = np.cumsum(pos_sorted); fp = np.cumsum(~pos_sorted)
        n_pos, n_neg = pos.sum(), (~pos).sum()
        last = np.r_[s_sorted[1:] != s_sorted[:-1], True]                     # end of each tie block
        tpr = np.r_[0.0, tp[last] / n_pos]; tnr = np.r_[1.0, 1.0 - fp[last] / n_neg]
        k = int(np.argmax(np.sqrt(tpr * tnr)))
        cuts = s_sorted[last]
        if k == 0:
            return float(cuts[0])                                             # nothing positive
        hi = cuts[k - 1]                                                       # lowest score called positive
        lo = cuts[k] if k < len(cuts) else hi - 1.0
        return float(0.5 * (hi + lo))

    def _loo_outputs(self, H, w, T, cf):
        """Exact leave-one-out outputs of the weighted ridge solution (balls and weights fixed)."""
        F = H @ self.Beta_
        Ainv_Ht = cho_solve(cf, H.T, check_finite=False)
        h = self.lam_ * w * np.einsum("ij,ji->i", H, Ainv_Ht)
        h = np.minimum(h, 1.0 - 1e-12)
        return (F - h[:, None] * T) / (1.0 - h[:, None])

    def _loo_membership(self, yi, cf):
        """s_i = sigmoid(m_i / temperature) with the exact leave-one-out margin m_i of the own label."""
        F = self._loo_outputs(self.H_, self.w_, self.T_, cf)
        own = F[np.arange(len(yi)), yi]
        F_other = F.copy(); F_other[np.arange(len(yi)), yi] = -np.inf
        return expit((own - F_other.max(axis=1)) / self.temperature)

    def _loo_intuitionistic(self, yi, cf):
        """IF triple of every sample from its leave-one-out margin and its ball's ambiguity."""
        mu = self._loo_membership(yi, cf)
        b = self.ball_b_[self.ball_of_] if self.hesitation else np.zeros(len(yi))
        nu = (1.0 - mu) * (1.0 - b)
        return mu, nu, 1.0 - mu - nu

    def _granular_intuitionistic(self, yi, cf):
        """Ball-level q-rung orthopair triple: rarity-calibrated membership with leave-one-out-trusted counts."""
        s = self._loo_membership(yi, cf) if self.loo_trust else np.ones(len(yi))
        M, C = len(self.balls_), self.n_classes_
        trusted = np.zeros((M, C))
        np.add.at(trusted, (self.ball_of_, yi), s)
        e = trusted / self.class_counts_[None, :]
        mu = e / e.sum(axis=1, keepdims=True)
        if not self.hesitation:
            b = np.zeros(M)
        elif self.hesitation_source == "entropy":
            with np.errstate(divide="ignore", invalid="ignore"):
                b = -np.where(mu > 0, mu * np.log(mu), 0.0).sum(axis=1) / np.log(C)
        else:
            b = self.ball_b_
        q = float(self.q_rung)
        rest = 1.0 - mu ** q                                                   # nu^q + pi^q
        nu = (rest * (1.0 - b)[:, None]) ** (1.0 / q)
        pi = (rest * b[:, None]) ** (1.0 / q)
        return s, mu, nu, pi

    def _refurbished_targets(self, yi, Y):
        """Own label keeps 1 - nu^q; nu^q moves to the other classes in proportion to their ball membership."""
        n = np.arange(len(yi))
        nu = self.gnu_[self.ball_of_, yi] ** float(self.q_rung)
        other = self.gmu_[self.ball_of_].copy(); other[n, yi] = 0.0
        tot = other.sum(axis=1, keepdims=True)
        share = np.where(tot > 0, other / np.where(tot > 0, tot, 1.0), (1.0 - Y) / max(self.n_classes_ - 1, 1))
        return (1.0 - nu)[:, None] * Y + nu[:, None] * share

    def _granular_factor(self, yi):
        """(1 - nu^q)^(1/q) of the own-label ball triple, optionally damped by its Szmidt-Kacprzyk entropy."""
        q = float(self.q_rung)
        mu, nu = self.gmu_[self.ball_of_, yi] ** q, self.gnu_[self.ball_of_, yi] ** q
        factor = (1.0 - nu) ** (1.0 / q)
        if self.entropy_damping > 0:
            pi = self.gpi_[self.ball_of_, yi] ** q
            E = (np.minimum(mu, nu) + pi) / np.maximum(np.maximum(mu, nu) + pi, 1e-12)
            factor = factor * (1.0 - self.entropy_damping * E)
        return factor

    def _oof_minority_scores(self, X, y, H, w, T, cf):
        """Out-of-sample minority scores o_min - o_maj on the training set."""
        k = self._minority_index()
        if self.fit_on == "samples" and cf is not None:
            F_loo = self._loo_outputs(H, w, T, cf)
            return F_loo[:, k] - np.delete(F_loo, k, axis=1).max(axis=1)
        scores = np.empty(len(y))
        n_splits = int(min(self.threshold_cv, self.class_counts_.min()))
        if n_splits < 2:
            return None
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        inner = clone(self).set_params(threshold="argmax")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for tr, te in cv.split(X, y):
                m = clone(inner).fit(X[tr], y[tr])
                S = m.decision_function(X[te])
                scores[te] = S[:, k] - np.delete(S, k, axis=1).max(axis=1)
        return scores

    def _fit_output(self, yi, w_base, Y):
        """Output layer for the current lam_: weighted ridge fit, then the LOO-trust rounds of the IF layer."""
        self.w_, self.T_ = w_base, Y
        self.Beta_, cf = self._solve(self.H_, self.w_, self.T_, self.lam_)
        if self.membership != "ball":
            rounds = int(self.trust_iterations) if self.membership == "granular" and self.loo_trust else 1
            for _ in range(rounds):
                if cf is None:
                    raise LinAlgError("leave-one-out membership needs a Cholesky factorisation")
                if self.membership == "loo":
                    self.loo_mu_, self.loo_nu_, self.loo_pi_ = self._loo_intuitionistic(yi, cf)
                    factor = 1.0 - self.loo_nu_
                else:
                    self.loo_s_, self.gmu_, self.gnu_, self.gpi_ = self._granular_intuitionistic(yi, cf)
                    factor = self._granular_factor(yi)
                    if self.refurbish:
                        self.T_ = self._refurbished_targets(yi, Y)
                w = w_base * factor
                self.w_ = w / w.mean() if self.normalize_weights and w.mean() > 0 else w
                self.Beta_, cf = self._solve(self.H_, self.w_, self.T_, self.lam_)
        return cf

    def _loo_criterion(self, yi, cf):
        """Exact leave-one-out G-mean of the current fit (with the G-mean threshold if threshold='auto')."""
        if cf is None:
            return -np.inf
        return self._criterion_from_loo(self._loo_outputs(self.H_, self.w_, self.T_, cf), yi)

    @staticmethod
    def loo_path(H, w, T, lams):
        """Exact leave-one-out outputs of the weighted ridge fit for every lam in `lams` from ONE eigendecomposition.

        With G = H^T W H = V diag(s) V^T and d_k(lam) = lam / (1 + lam s_k):
            Beta(lam) = V diag(d) V^T H^T W T,   F(lam) = (H V) diag(d) (V^T H^T W T),
            h_i(lam)  = lam w_i h_i^T (I + lam G)^{-1} h_i = w_i sum_k (H V)_ik^2 d_k,
            F_loo     = (F - h T) / (1 - h)                      (row-wise; exact, no refitting).
        Cost: O(N P^2 + P^3) once, then O(N P + P C) per lam, instead of O(N P^2 + P^3) per lam.
        Yields (lam, F_loo) pairs."""
        G = (H.T * w[None, :]) @ H
        s_eig, V = np.linalg.eigh(G)
        s_eig = np.clip(s_eig, 0.0, None)
        HV = H @ V
        HV2 = HV ** 2
        B0 = V.T @ ((H.T * w[None, :]) @ T)
        for lam in lams:
            d = lam / (1.0 + lam * s_eig)
            F = HV @ (d[:, None] * B0)
            h = np.minimum(w * (HV2 @ d), 1.0 - 1e-12)
            yield lam, (F - h[:, None] * T) / (1.0 - h[:, None])

    def _criterion_from_loo(self, F, yi):
        """G-mean of the leave-one-out outputs F (with the G-mean threshold if threshold='auto')."""
        if self.threshold == "auto" and self.n_classes_ == 2:
            k = self._minority_index()
            s = F[:, k] - np.delete(F, k, axis=1).max(axis=1)
            pos = yi == k
            c = self._best_gmean_cut(s, pos)
            pred_pos = s > c
            tpr, tnr = (pred_pos & pos).sum() / max(pos.sum(), 1), (~pred_pos & ~pos).sum() / max((~pos).sum(), 1)
            return float(np.sqrt(tpr * tnr))
        pred = F.argmax(axis=1)
        rec = np.array([(pred[yi == c] == c).mean() for c in range(self.n_classes_)])
        return float(np.prod(rec) ** (1.0 / self.n_classes_))

    # ---------------------------------------------------------------- API
    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=float)
        self.lambda_n_ = self._validate_params()
        self.classes_, yi = np.unique(y, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        if self.n_classes_ < 2:
            raise ValueError("need at least two classes")
        self.n_features_in_ = X.shape[1]

        self.scaler_ = StandardScaler() if self.standardize else None
        Xs = self.scaler_.fit_transform(X) if self.standardize else X

        self.class_counts_ = np.bincount(yi, minlength=self.n_classes_).astype(float)
        self.R_ = self.class_counts_.max() / self.class_counts_                # class rarity
        self.Rmax_ = float(self.R_.max())

        self.balls_ = self._granularize(Xs, yi) if self.granular else self._point_balls(Xs, yi)
        self.mu_, self.nu_, self.pi_, T_ball, w_ball = self._if_reliability(Xs)

        rng = np.random.default_rng(self.random_state)
        d = Xs.shape[1]
        self.W_ = rng.normal(0.0, 1.0, size=(d, self.hidden_units)) / np.sqrt(max(d, 1))
        self.bias_ = rng.normal(0.0, 1.0, size=self.hidden_units)

        if self.fit_on == "centers":
            self.T_, self.w_ = T_ball, w_ball
            self.H_ = self._features(np.vstack([b.center for b in self.balls_]))
        else:
            self.w_, self.T_ = self._sample_design(yi)
            self.H_ = self._features(Xs)
        w_base, Y = self.w_.copy(), self.T_.copy()
        if self.loo_select is None:
            self.lam_ = float(self.lam)
            cf = self._fit_output(yi, w_base, Y)
        else:
            # closed-form model selection: every candidate lam (and, for alpha_grid, class-cost exponent) is
            # scored by the exact leave-one-out G-mean of the complete fit (trust rounds included)
            alphas = [self.alpha] if self.alpha_grid is None else list(self.alpha_grid)
            best, self.loo_path_ = None, []
            for a in alphas:
                wa = w_base * np.power(self.R_[yi], a - self.alpha)
                wa = wa / wa.mean() if self.normalize_weights and wa.mean() > 0 else wa
                if self.membership == "ball":          # weights do not depend on lam: whole path, one eigh
                    scored = [(float(lam), self._criterion_from_loo(F, yi))
                              for lam, F in self.loo_path(self.H_, wa, Y, self.loo_select)]
                else:                                   # LOO-trust rounds re-weight per lam: refit each lam
                    scored = []
                    for lam in self.loo_select:
                        self.lam_ = float(lam)
                        scored.append((float(lam), self._loo_criterion(yi, self._fit_output(yi, wa, Y))))
                for lam, score in scored:
                    self.loo_path_.append((a, lam, score))
                    if best is None or score > best[0] + 1e-12:
                        best = (score, a, lam)
            _, self.alpha_, self.lam_ = best
            wa = w_base * np.power(self.R_[yi], self.alpha_ - self.alpha)
            wa = wa / wa.mean() if self.normalize_weights and wa.mean() > 0 else wa
            cf = self._fit_output(yi, wa, Y)

        self.offset_ = np.zeros(self.n_classes_)
        self.threshold_ = 0.0
        if self.threshold == "auto" and self.n_classes_ == 2:
            s = self._oof_minority_scores(X, y, self.H_, self.w_, self.T_, cf)
            if s is not None and np.all(np.isfinite(s)):
                self.threshold_ = self._best_gmean_cut(s, yi == self._minority_index())
                self.offset_[self._minority_index()] = -self.threshold_
        return self

    def decision_function(self, X):
        check_is_fitted(self, "Beta_")
        X = check_array(X, dtype=float)
        Xs = self.scaler_.transform(X) if self.standardize else X
        return self._features(Xs) @ self.Beta_ + self.offset_[None, :]

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]

    def predict_proba(self, X):
        """Softmax of the output scores: a monotone score transform for
        ranking metrics, not a calibrated probability."""
        s = self.decision_function(X)
        s = s - s.max(axis=1, keepdims=True)
        e = np.exp(s)
        return e / e.sum(axis=1, keepdims=True)

    # --------------------------------------------------------- diagnostics
    @property
    def n_balls_(self):
        return len(self.balls_)

    def objective(self, B=None):
        B = self.Beta_ if B is None else B
        Rs = self.H_ @ B - self.T_
        return 0.5 * np.sum(B ** 2) + 0.5 * self.lam_ * np.sum(self.w_[:, None] * Rs ** 2)

    def gradient(self, B=None):
        B = self.Beta_ if B is None else B
        return B + self.lam_ * (self.H_.T * self.w_[None, :]) @ (self.H_ @ B - self.T_)

    def ball_frame(self):
        import pandas as pd
        rows = []
        for j, b in enumerate(self.balls_):
            r = dict(ball=j, n=b.n, depth=b.depth, radius=b.radius,
                     dominant=self.classes_[b.dominant], purity_raw=b.purity_raw,
                     purity_bal=b.purity_bal, A=b.A, tau=b.tau, stop=b.stop_reason,
                     b=b.b, D=b.D, pi_bar=b.pi_bar, Q=b.Q, R=b.R, w_raw=b.w_raw, w=b.w)
            for c, pc in zip(self.classes_, b.p):
                r[f"p[{c}]"] = pc
            rows.append(r)
        return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Scores and named variants
# ----------------------------------------------------------------------------
def minority_score(model, X, minority_label):
    """Continuous minority-class score o_min(x) - max_{c != min} o_c(x)."""
    S = model.decision_function(X)
    k = int(np.where(model.classes_ == minority_label)[0][0])
    others = np.delete(S, k, axis=1)
    return S[:, k] - others.max(axis=1)


VARIANTS = {
    # learners on samples (every sample is its own ball)
    "RVFL":                  dict(granular=False, alpha=0.0, beta=0.0, target="hard", reliability="none"),
    "CW-RVFL":               dict(granular=False, alpha=1.0, beta=0.0, target="hard", reliability="none"),
    # proposed model and its class-weighted control with the same intercept and threshold options
    "CW-RVFL (tuned)":       dict(granular=False, alpha=1.0, beta=0.0, target="hard", reliability="none",
                                  output_bias=True, threshold="auto", lam=0.1),
    "AIG-IFRVFL (tuned)":    dict(granular=True, purity="balanced", alpha=1.0, beta=1.0, target="hard",
                                  reliability="support_compactness", fit_on="samples", consistency=1.0,
                                  output_bias=True, threshold="argmax", lam=0.1),
    # leave-one-out IF layer: membership from the exact LOO margin, hesitation from the ball ambiguity
    "AIG-IFRVFL (LOO)":      dict(granular=True, purity="balanced", alpha=1.0, beta=0.0, target="hard",
                                  reliability="support_compactness", fit_on="samples", consistency=0.0,
                                  output_bias=True, threshold="argmax", lam=0.1, membership="loo",
                                  temperature=0.25, hesitation=True),
    # granular IF layer: ball membership with leave-one-out-trusted counts, hesitation from the ball ambiguity,
    # trust recomputed over three self-consistent rounds; q_rung = 1 (intuitionistic) by default
    "AIG-IFRVFL (GIF)":      dict(granular=True, purity="balanced", alpha=1.0, beta=0.0, target="hard",
                                  reliability="support_compactness", fit_on="samples", consistency=0.0,
                                  output_bias=True, threshold="argmax", lam=0.1, membership="granular",
                                  temperature=0.25, hesitation=True, trust_iterations=3),
}


# CS-LOO-RVFL: cost-sensitive RVFL whose ridge constant lam, class-cost exponent alpha and decision threshold are
# selected inside the model by the exact closed-form leave-one-out G-mean (no resampling of either class), averaged
# over a small ensemble of random hidden layers.
LOO_LAMBDAS = (1e-2, 1e-1, 1.0, 10.0, 100.0)
VARIANTS["CS-LOO-RVFL"] = dict(granular=False, alpha=1.0, beta=0.0, target="hard", reliability="none",
                               fit_on="samples", output_bias=True, threshold="auto", lam=0.1,
                               loo_select=LOO_LAMBDAS, alpha_grid=(0.5, 1.0, 2.0))


def make_variant(name, **overrides):
    params = dict(VARIANTS[name])
    params.update(overrides)
    return AIGIFRVFL(**params)


class SeedEnsemble(ClassifierMixin, BaseEstimator):
    """Average of the decision functions of `n` copies of an estimator that differ only in their random seed
    (the random hidden layer).  Parameters of the base estimator are set with the prefix `estimator__`."""

    def __init__(self, estimator=None, n=5):
        self.estimator = estimator
        self.n = n

    def fit(self, X, y):
        seed = self.estimator.get_params().get("random_state") or 0
        self.estimators_ = [clone(self.estimator).set_params(random_state=seed + k).fit(X, y) for k in range(self.n)]
        self.classes_ = self.estimators_[0].classes_
        return self

    def decision_function(self, X):
        return np.mean([e.decision_function(X) for e in self.estimators_], axis=0)

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]


def make_cs_loo_rvfl(n_ensemble=5, **overrides):
    """The proposed CS-LOO-RVFL (an ensemble of `n_ensemble` self-tuned cost-sensitive RVFLs)."""
    base = make_variant("CS-LOO-RVFL", **overrides)
    return base if n_ensemble <= 1 else SeedEnsemble(base, n_ensemble)
