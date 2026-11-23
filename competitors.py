"""
Re-implementations of published RVFL-family competitors (scikit-learn estimators).

GBRVFL        M. Sajid, A. Quadir, M. Tanveer, "GB-RVFL: Fusion of randomized neural network and granular
              ball computing", Pattern Recognition 159 (2025) 111142.  Algorithm 1 and Eq. (25): balls are
              split by 2-means until their purity reaches the threshold rho; the RVFL is trained on the ball
              centres with the ball (majority) labels; Omega = (D'D + I/C)^{-1} D'W with D = [hidden, centres].

GEIFRVFLCIL   M. A. Ganaie, M. Sajid, A. K. Malik, M. Tanveer, "Graph embedded intuitionistic fuzzy random
              vector functional link neural network for class imbalance learning", IEEE TNNLS (2024).
              Eqs. (3)-(27): IF scores from a Gaussian-kernel membership / heterogeneous-neighbour
              non-membership (IFTWSVM scheme, radius alpha = largest class radius as in the authors' code),
              class-imbalance weights d+ = 1 (minority), d- = n+/n- (majority), LDA graph embedding of
              Z = [X, H, 1] with G = G_p^{-1} G_i, and the closed form of Eq. (23).  The LDA penalty scatter
              G_p has rank C-1, so it is inverted with a ridge of 1e-3 * mean(diag(G_p)).

IFRVFL        Intuitionistic fuzzy RVFL: the special case of GEIFRVFLCIL without graph embedding and without
              class-imbalance weights, beta = (I/C + Z'SZ)^{-1} Z'SY.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

__all__ = ["GBRVFL", "GEIFRVFLCIL", "IFRVFL", "if_scores"]


def _activation(name, A):
    if name == "relu":
        return np.maximum(A, 0.0)
    if name == "sigmoid":
        return expit(A)
    return np.tanh(A)


def _two_means(X, rng, n_init=3, max_iter=100):
    """Lloyd 2-means with k-means++ seeding; returns labels in {0, 1}."""
    n = X.shape[0]
    best, best_inertia = None, np.inf
    for _ in range(n_init):
        c0 = X[rng.integers(n)]
        d0 = ((X - c0) ** 2).sum(1)
        if d0.sum() == 0:
            break
        C = np.vstack([c0, X[rng.choice(n, p=d0 / d0.sum())]])
        for _ in range(max_iter):
            lab = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
            if lab.min() == lab.max():
                break
            C_new = np.vstack([X[lab == 0].mean(0), X[lab == 1].mean(0)])
            if np.allclose(C_new, C, rtol=0.0, atol=1e-10):
                break
            C = C_new
        D = ((X[:, None, :] - C[None]) ** 2).sum(-1)
        lab = D.argmin(1)
        inertia = D[np.arange(n), lab].sum()
        if lab.min() != lab.max() and inertia < best_inertia:
            best, best_inertia = lab, inertia
    return best


# ----------------------------------------------------------------------------
# GB-RVFL
# ----------------------------------------------------------------------------
class GBRVFL(ClassifierMixin, BaseEstimator):
    """Granular-ball RVFL (Sajid, Quadir and Tanveer, 2025)."""

    def __init__(self, purity=0.9, C=1.0, hidden_units=103, activation="sigmoid", standardize=True,
                 random_state=0):
        self.purity = purity
        self.C = C
        self.hidden_units = hidden_units
        self.activation = activation
        self.standardize = standardize
        self.random_state = random_state

    def _balls(self, X, yi, rng):
        queue, centres, labels = [np.arange(len(yi))], [], []
        while queue:
            idx = queue.pop()
            counts = np.bincount(yi[idx], minlength=self.n_classes_)
            if counts.max() / idx.size < self.purity and idx.size > 1:
                lab = _two_means(X[idx], rng)
                if lab is not None:
                    queue += [idx[lab == 0], idx[lab == 1]]
                    continue
            centres.append(X[idx].mean(0))
            labels.append(int(np.argmax(counts)))
        return np.vstack(centres), np.array(labels)

    def _hidden(self, X):
        return _activation(self.activation, X @ self.W_ + self.b_)

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=float)
        self.classes_, yi = np.unique(y, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        self.n_features_in_ = X.shape[1]
        self.scaler_ = StandardScaler().fit(X) if self.standardize else None
        Xs = self.scaler_.transform(X) if self.standardize else X
        rng = np.random.default_rng(self.random_state)
        O, w = self._balls(Xs, yi, rng)
        self.n_balls_ = len(w)
        self.W_ = rng.uniform(-1.0, 1.0, size=(Xs.shape[1], self.hidden_units))
        self.b_ = rng.uniform(0.0, 1.0, size=self.hidden_units)
        D = np.hstack([self._hidden(O), O])
        Wt = np.eye(self.n_classes_)[w]
        k, p = D.shape
        if p <= k:
            self.Omega_ = np.linalg.solve(D.T @ D + np.eye(p) / self.C, D.T @ Wt)
        else:
            self.Omega_ = D.T @ np.linalg.solve(np.eye(k) / self.C + D @ D.T, Wt)
        return self

    def decision_function(self, X):
        check_is_fitted(self, "Omega_")
        X = check_array(X, dtype=float)
        Xs = self.scaler_.transform(X) if self.standardize else X
        return np.hstack([self._hidden(Xs), Xs]) @ self.Omega_

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]


# ----------------------------------------------------------------------------
# Intuitionistic fuzzy scores (IFTWSVM scheme)
# ----------------------------------------------------------------------------
def if_scores(X, yi, mu):
    """IF score of every sample: kernel membership to its class centre and the fraction of other-class
    samples among its kernel neighbours within radius alpha (the largest class radius)."""
    sq = (X ** 2).sum(1)
    K = np.exp(-np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0.0) / mu ** 2)
    r = np.empty(len(yi))
    for c in np.unique(yi):
        m = yi == c
        Kc = K[np.ix_(m, m)]
        r[m] = np.sqrt(np.maximum(1.0 - 2.0 * Kc.mean(1) + Kc.mean(), 0.0))
    rmax = {c: r[yi == c].max() for c in np.unique(yi)}
    alpha = max(rmax.values())
    mem = 1.0 - r / (np.array([rmax[c] for c in yi]) + 1e-4)
    DD = np.sqrt(np.maximum(2.0 * (1.0 - K), 0.0))
    nb = DD < alpha
    np.fill_diagonal(nb, False)
    hetero = (nb & (yi[:, None] != yi[None, :])).sum(1)
    total = nb.sum(1)
    ro = np.divide(hetero, total, out=np.zeros(len(yi)), where=total > 0)
    nu = (1.0 - mem) * ro
    s = np.where(nu == 0, mem, np.where(mem <= nu, 0.0, (1.0 - nu) / np.maximum(2.0 - mem - nu, 1e-12)))
    return np.clip(s, 0.0, 1.0)


# ----------------------------------------------------------------------------
# GE-IFRVFL-CIL and IF-RVFL
# ----------------------------------------------------------------------------
class GEIFRVFLCIL(ClassifierMixin, BaseEstimator):
    """Graph-embedded intuitionistic fuzzy RVFL for class imbalance learning (Ganaie et al., 2024),
    binary problems, LDA graph embedding (GE-IFRVFL-CIL-1)."""

    def __init__(self, C=1.0, mu=1.0, theta=1e-3, hidden_units=103, graph=True, class_weighting=True,
                 standardize=True, random_state=0):
        self.C = C
        self.mu = mu
        self.theta = theta
        self.hidden_units = hidden_units
        self.graph = graph
        self.class_weighting = class_weighting
        self.standardize = standardize
        self.random_state = random_state

    def _design(self, Xs):
        H = np.maximum(Xs @ self.W_ + self.b_, 0.0)
        return np.hstack([Xs, H, np.ones((Xs.shape[0], 1))])

    @staticmethod
    def _lda_graph(Z, yi):
        """G = G_p^{-1} G_i for the LDA intrinsic / penalty graphs: G_i = within-class scatter,
        G_p = between-class scatter of the rows of Z."""
        m = Z.mean(0)
        Gi = np.zeros((Z.shape[1],) * 2)
        Gp = np.zeros_like(Gi)
        for c in np.unique(yi):
            Zc = Z[yi == c]
            mc = Zc.mean(0)
            Gi += (Zc - mc).T @ (Zc - mc)
            Gp += len(Zc) * np.outer(mc - m, mc - m)
        ridge = 1e-3 * max(np.trace(Gp) / Gp.shape[0], 1e-12)
        return np.linalg.solve(Gp + ridge * np.eye(Gp.shape[0]), Gi)

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=float)
        self.classes_, yi = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError("GE-IFRVFL-CIL is defined for binary problems")
        self.n_features_in_ = X.shape[1]
        self.scaler_ = StandardScaler().fit(X) if self.standardize else None
        Xs = self.scaler_.transform(X) if self.standardize else X
        counts = np.bincount(yi)
        pos = int(np.argmin(counts))                                    # minority = positive class
        rng = np.random.default_rng(self.random_state)
        self.W_ = rng.uniform(-1.0, 1.0, size=(Xs.shape[1], self.hidden_units))
        self.b_ = rng.uniform(0.0, 1.0, size=self.hidden_units)
        Z = self._design(Xs)
        S = if_scores(Xs, yi, self.mu)
        d_pos, d_neg = (1.0, counts[pos] / counts[1 - pos]) if self.class_weighting else (1.0, 1.0)
        l_pos, l_neg = self.C * d_pos, self.C * d_neg
        s = np.where(yi == pos, (1.0 + l_pos / l_neg) * S, (1.0 + l_neg / l_pos) * S)
        p = Z.shape[1]
        reg = np.eye(p)
        if self.graph and self.theta > 0:
            reg = reg + self.theta * self._lda_graph(Z, yi)
        A = (1.0 / l_pos + 1.0 / l_neg) * reg + (Z.T * s) @ Z
        Y = np.eye(2)[yi]
        self.beta_ = np.linalg.solve(A, (Z.T * s) @ Y)
        return self

    def decision_function(self, X):
        check_is_fitted(self, "beta_")
        X = check_array(X, dtype=float)
        Xs = self.scaler_.transform(X) if self.standardize else X
        return self._design(Xs) @ self.beta_

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]


class IFRVFL(GEIFRVFLCIL):
    """Intuitionistic fuzzy RVFL: GE-IFRVFL-CIL without graph embedding and class-imbalance weights."""

    def __init__(self, C=1.0, mu=1.0, hidden_units=103, standardize=True, random_state=0):
        super().__init__(C=C, mu=mu, theta=0.0, hidden_units=hidden_units, graph=False,
                         class_weighting=False, standardize=standardize, random_state=random_state)

    def get_params(self, deep=True):
        return {"C": self.C, "mu": self.mu, "hidden_units": self.hidden_units,
                "standardize": self.standardize, "random_state": self.random_state}
