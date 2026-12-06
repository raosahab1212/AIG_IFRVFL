"""Tests for aig_ifrvfl.py.  Run:  python -m pytest -q test_aig_ifrvfl.py  (or  python test_aig_ifrvfl.py)."""
import warnings

import numpy as np
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.datasets import make_classification
from sklearn.model_selection import GridSearchCV

from aig_ifrvfl import AIGIFRVFL, VARIANTS, make_variant, minority_score


def data(n=600, ir=9.0, seed=0, n_classes=2):
    w = [ir / (1 + ir), 1 / (1 + ir)] if n_classes == 2 else [0.8, 0.15, 0.05]
    return make_classification(n_samples=n, n_features=8, n_informative=5, n_redundant=1,
                               n_classes=n_classes, n_clusters_per_class=1, weights=w,
                               flip_y=0.02, random_state=seed)


def test_if_triple_and_weights_are_valid():
    X, y = data()
    for name in VARIANTS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = make_variant(name).fit(X, y)
        assert np.allclose(m.mu_ + m.nu_ + m.pi_, 1.0)
        assert np.all(m.w_ >= 0) and np.isclose(m.w_.mean(), 1.0)


def test_kdtree_opposing_distance_matches_bruteforce():
    X, y = data(n=400)
    m = make_variant("CW-RVFL").fit(X, y)                       # M = N point balls
    C = np.vstack([b.center for b in m.balls_]); dom = np.array([b.dominant for b in m.balls_])
    D = np.linalg.norm(C[:, None] - C[None], axis=-1)
    D[dom[:, None] == dom[None, :]] = np.inf
    assert np.allclose([b.d_opp for b in m.balls_], D.min(1))


def test_closed_form_loo_matches_refit():
    X, y = data(n=150)
    m = make_variant("AIG-IFRVFL (tuned)", random_state=1).fit(X, y)
    H, w, T, lam = m.H_, m.w_, m.T_, m.lam
    k = m._minority_index()
    _, cf = m._solve(H, w, T, lam)
    s_loo = m._oof_minority_scores(X, y, H, w, T, cf)
    for i in [0, 7, 42, 99]:
        keep = np.arange(len(y)) != i
        B, _ = m._solve(H[keep], w[keep], T[keep], lam)
        f = H[i] @ B
        assert np.isclose(s_loo[i], f[k] - np.delete(f, k).max(), atol=1e-8)


def test_loo_membership_matches_refit_and_weights():
    """mu_i = sigmoid(m_i / t) with the exact LOO margin of the first fit; omega = omega_0 (1 - nu), normalised."""
    X, y = data(n=150)
    loo = make_variant("AIG-IFRVFL (LOO)", random_state=1, temperature=0.5).fit(X, y)
    first = make_variant("AIG-IFRVFL (LOO)", random_state=1, membership="ball").fit(X, y)
    H, w, T, lam = first.H_, first.w_, first.T_, first.lam
    for i in [0, 7, 42, 99]:
        keep = np.arange(len(y)) != i
        B, _ = first._solve(H[keep], w[keep], T[keep], lam)
        f = H[i] @ B
        margin = f[y[i]] - f[1 - y[i]]
        assert np.isclose(loo.loo_mu_[i], 1.0 / (1.0 + np.exp(-margin / 0.5)), atol=1e-8)
    assert np.allclose(loo.loo_mu_ + loo.loo_nu_ + loo.loo_pi_, 1.0)
    assert np.all((loo.loo_nu_ >= 0) & (loo.loo_pi_ >= 0))
    w_expected = w * (1.0 - loo.loo_nu_)
    assert np.allclose(loo.w_, w_expected / w_expected.mean())
    no_hes = make_variant("AIG-IFRVFL (LOO)", random_state=1, temperature=0.5, hesitation=False).fit(X, y)
    assert np.allclose(no_hes.loo_pi_, 0.0) and np.allclose(no_hes.loo_mu_, loo.loo_mu_)


def test_granular_if_layer():
    """Ball IF triple from LOO-trusted counts; weights omega_0 (1 - nu_{j(i), y_i}); unit trust gives Definition 1."""
    X, y = data(n=300)
    g = make_variant("AIG-IFRVFL (GIF)", random_state=1, n_max=50).fit(X, y)
    first = make_variant("AIG-IFRVFL (GIF)", random_state=1, n_max=50, membership="ball").fit(X, y)
    trusted = np.zeros_like(g.gmu_)
    np.add.at(trusted, (g.ball_of_, y), g.loo_s_)
    e = trusted / g.class_counts_[None, :]
    assert np.allclose(g.gmu_, e / e.sum(1, keepdims=True))
    assert np.allclose(g.gmu_ + g.gnu_ + g.gpi_, 1.0)
    assert np.all((g.gmu_ >= 0) & (g.gnu_ >= 0) & (g.gpi_ >= -1e-12))
    w_expected = first.w_ * (1.0 - g.gnu_[g.ball_of_, y])
    assert np.allclose(g.w_, w_expected / w_expected.mean())
    unit = make_variant("AIG-IFRVFL (GIF)", random_state=1, n_max=50, loo_trust=False).fit(X, y)
    assert np.allclose(unit.gmu_, unit.mu_)


def test_iterated_trust_and_refurbishment():
    """Round k recomputes the LOO trust from the round k-1 fit; refurbished targets are (1 - nu) e_y + nu e_other."""
    X, y = data(n=300)
    kw = dict(random_state=1, n_max=50)
    one = make_variant("AIG-IFRVFL (GIF)", trust_iterations=1, **kw).fit(X, y)
    two = make_variant("AIG-IFRVFL (GIF)", trust_iterations=2, **kw).fit(X, y)
    base = make_variant("AIG-IFRVFL (GIF)", membership="ball", **kw).fit(X, y)
    _, cf = one._solve(one.H_, one.w_, one.T_, one.lam)
    s, mu, nu, _ = one._granular_intuitionistic(y, cf)            # trust of round 2, from the round-1 fit
    assert np.allclose(s, two.loo_s_) and np.allclose(nu, two.gnu_)
    w = base.w_ * (1.0 - nu[one.ball_of_, y])
    assert np.allclose(two.w_, w / w.mean())
    assert not np.allclose(one.w_, two.w_)
    ref = make_variant("AIG-IFRVFL (GIF)", trust_iterations=2, refurbish=True, **kw).fit(X, y)
    nu_own = ref.gnu_[ref.ball_of_, y]
    Y = np.eye(2)[y]
    assert np.allclose(ref.T_, (1.0 - nu_own)[:, None] * Y + nu_own[:, None] * (1.0 - Y))
    assert np.allclose(ref.T_.sum(1), 1.0) and np.all(ref.T_ >= 0)


def test_q_rung_orthopair_layer():
    """mu^q + nu^q + pi^q = 1 with nu^q = (1 - mu^q)(1 - b), pi^q = (1 - mu^q) b; weights (1 - nu^q)^(1/q)."""
    X, y = data(n=300)
    kw = dict(random_state=1, n_max=50)
    base = make_variant("AIG-IFRVFL (GIF)", membership="ball", **kw).fit(X, y)
    ref = make_variant("AIG-IFRVFL (GIF)", **kw).fit(X, y)
    one = make_variant("AIG-IFRVFL (GIF)", q_rung=1, **kw).fit(X, y)
    assert np.allclose(ref.w_, one.w_) and np.allclose(ref.gpi_, (1 - ref.gmu_) * ref.ball_b_[:, None])
    for q in (2.0, 3.0):
        m = make_variant("AIG-IFRVFL (GIF)", q_rung=q, **kw).fit(X, y)
        mu, nu, pi = m.gmu_, m.gnu_, m.gpi_
        assert np.allclose(mu ** q + nu ** q + pi ** q, 1.0)
        assert np.all((nu >= 0) & (nu <= 1) & (pi >= 0) & (pi <= 1))
        assert np.allclose(nu ** q, (1 - mu ** q) * (1 - m.ball_b_)[:, None])
        f = (1 - nu[m.ball_of_, y] ** q) ** (1 / q)
        w = base.w_ * f
        assert np.allclose(m.w_, w / w.mean())
    # higher q down-weights an untrusted label less: factor increases with q for fixed mu < 1, b < 1
    mu, b = 0.3, 0.2
    fac = [(1 - (1 - mu ** q) * (1 - b)) ** (1 / q) for q in (1, 2, 3)]
    assert fac[0] < fac[1] < fac[2]


def test_entropy_assisted_options():
    """Entropy hesitation h_j = -sum mu log mu / log C; Szmidt-Kacprzyk damping 1 - d (min(mu,nu)+pi)/(max(mu,nu)+pi)."""
    X, y = data(n=300)
    ent = make_variant("AIG-IFRVFL (GIF)", random_state=1, n_max=50, hesitation_source="entropy").fit(X, y)
    mu = ent.gmu_
    h = -np.where(mu > 0, mu * np.log(np.where(mu > 0, mu, 1.0)), 0.0).sum(1) / np.log(2)
    assert np.allclose(ent.gpi_, (1.0 - mu) * h[:, None])
    assert np.allclose(ent.gmu_ + ent.gnu_ + ent.gpi_, 1.0)
    damp = make_variant("AIG-IFRVFL (GIF)", random_state=1, n_max=50, entropy_damping=0.5).fit(X, y)
    first = make_variant("AIG-IFRVFL (GIF)", random_state=1, n_max=50, membership="ball").fit(X, y)
    m, n = damp.gmu_[damp.ball_of_, y], damp.gnu_[damp.ball_of_, y]
    p = 1.0 - m - n
    E = (np.minimum(m, n) + p) / (np.maximum(m, n) + p)
    w_expected = first.w_ * (1.0 - n) * (1.0 - 0.5 * E)
    assert np.allclose(damp.w_, w_expected / w_expected.mean())


def test_seed_ensemble_and_variant_specs():
    """The ensemble averages its members; every candidate entry builds a pipeline with matching parameter names."""
    from run_experiments import CANDIDATE_MODELS, SeedEnsemble, build_model
    X, y = data(n=200)
    ens = SeedEnsemble(make_variant("AIG-IFRVFL (GIF)", random_state=3), n=3).fit(X, y)
    members = [make_variant("AIG-IFRVFL (GIF)", random_state=3 + k).fit(X, y).decision_function(X) for k in range(3)]
    assert np.allclose(ens.decision_function(X), np.mean(members, axis=0))
    assert set(ens.predict(X)) <= set(np.unique(y))
    for name in CANDIDATE_MODELS:
        est, space = build_model(name, 0, CANDIDATE_MODELS)
        valid = est.get_params(deep=True)
        assert all(k in valid for k in space), (name, [k for k in space if k not in valid])
    est, space = build_model("AIG GIF ensemble x5", 0, CANDIDATE_MODELS)
    est.set_params(**{k: v[0] for k, v in space.items()}).fit(X, y)
    assert len(est[-1].estimators_) == 5


def test_threshold_offset_is_consistent():
    X, y = data(ir=15)
    m = make_variant("AIG-IFRVFL (tuned)", threshold="auto").fit(X, y)
    mino = m.classes_[m._minority_index()]
    s = minority_score(m, X, mino)
    assert np.array_equal(m.predict(X) == mino, s > 0)
    assert m.offset_[m._minority_index()] == -m.threshold_
    plain = clone(m).set_params(threshold="argmax").fit(X, y)
    assert np.allclose(plain.offset_, 0.0)


def test_best_gmean_cut_is_optimal():
    r = np.random.default_rng(0)
    for _ in range(20):
        pos = r.random(200) < 0.1
        s = np.round(r.normal(size=200) + 1.5 * pos, 1)            # ties included
        c = AIGIFRVFL._best_gmean_cut(s, pos)
        g = lambda t: np.sqrt(((s > t) & pos).sum() / pos.sum() * ((s <= t) & ~pos).sum() / (~pos).sum())
        assert np.isclose(g(c), max(g(t) for t in np.r_[s, s.min() - 1]))


def test_fast_two_means_objective_close_to_sklearn():
    X, _ = data(n=500)
    m = AIGIFRVFL(kmeans_n_init=5); m._km_rng = np.random.default_rng(0)
    lab = m._two_means(X)
    inertia = sum(((X[lab == c] - X[lab == c].mean(0)) ** 2).sum() for c in (0, 1))
    ref = KMeans(2, n_init=5, random_state=0).fit(X).inertia_
    assert inertia <= ref * 1.02


def test_samples_mode_equals_centers_mode_for_point_balls():
    X, y = data(n=300)
    a = make_variant("CW-RVFL", output_bias=True, fit_on="centers").fit(X, y)
    b = make_variant("CW-RVFL", output_bias=True, fit_on="samples").fit(X, y)
    assert np.allclose(a.Beta_, b.Beta_)


def test_api_string_labels_multiclass_and_gridsearch():
    X, y = data(n=500, n_classes=3)
    ys = np.array(["a", "b", "c"])[y]
    for name in VARIANTS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = make_variant(name).fit(X, ys)
        assert set(m.predict(X)) <= set(ys)
        assert np.allclose(m.predict_proba(X).sum(1), 1.0)
    gs = GridSearchCV(make_variant("AIG-IFRVFL (tuned)"), {"lam": [0.1, 1.0]}, cv=3).fit(X, ys)
    assert gs.best_params_["lam"] in (0.1, 1.0)


def test_invalid_params_raise():
    X, y = data(n=100)
    for bad in [dict(fit_on="x"), dict(threshold="x"), dict(consistency=-1), dict(kmeans_impl="x"),
                dict(threshold_cv=1), dict(hidden_units=-1), dict(membership="x"),
                dict(membership="loo", fit_on="centers"), dict(membership="granular", fit_on="centers"),
                dict(hesitation_source="x"), dict(entropy_damping=1.5), dict(trust_iterations=0),
                dict(q_rung=0.5), dict(membership="loo", fit_on="samples", temperature=0)]:
        try:
            AIGIFRVFL(**bad).fit(X, y)
        except ValueError:
            continue
        raise AssertionError(f"no error for {bad}")


def test_lda_graph_matches_laplacian_definition():
    """G_i = Z'LZ and G_p = Z'UZ with the LDA graph weights of GE-IFRVFL-CIL (Eqs. 26-27)."""
    from competitors import GEIFRVFLCIL
    rng = np.random.default_rng(0)
    Z, yi = rng.normal(size=(40, 5)), np.r_[np.zeros(30, int), np.ones(10, int)]
    N, n = len(yi), np.bincount(yi)
    same = yi[:, None] == yi[None, :]
    D_int = np.where(same, 1.0 / n[yi][:, None], 0.0)
    D_pen = np.where(same, 1.0 / N - 1.0 / n[yi][:, None], 1.0 / N)
    L = np.diag(D_int.sum(1)) - D_int
    U = np.diag(D_pen.sum(1)) - D_pen
    Gi, Gp = Z.T @ L @ Z, Z.T @ U @ Z
    ridge = 1e-3 * np.trace(Gp) / Gp.shape[0]
    assert np.allclose(GEIFRVFLCIL._lda_graph(Z, yi), np.linalg.solve(Gp + ridge * np.eye(5), Gi))


def test_competitors_fit_and_scores():
    from competitors import GBRVFL, GEIFRVFLCIL, IFRVFL, if_scores
    X, y = data(n=300, ir=8)
    s = if_scores(X, y, 2.0)
    assert np.all((s >= 0) & (s <= 1))
    for m in [GBRVFL(purity=0.95), GEIFRVFLCIL(), IFRVFL(), clone(IFRVFL(C=10.0))]:
        m.fit(X, y)
        assert m.decision_function(X).shape == (len(y), 2)
        assert (m.predict(X) == y).mean() > 0.8


def test_cs_loo_selection_is_exact_leave_one_out():
    """CS-LOO-RVFL: the LOO G-mean used for selection equals the G-mean of brute-force refits without each sample,
    and the selected (lam, alpha) maximises it over the grid."""
    from aig_ifrvfl import LOO_LAMBDAS
    X, y = data(n=120, ir=5.0, seed=4)
    m = make_variant("CS-LOO-RVFL", threshold="argmax", hidden_units=30, random_state=2).fit(X, y)
    assert m.lam_ in LOO_LAMBDAS and m.alpha_ in (0.5, 1.0, 2.0)
    best = max(sc for _, _, sc in m.loo_path_)
    assert np.isclose(next(sc for a, l, sc in m.loo_path_ if a == m.alpha_ and l == m.lam_), best)
    yi = np.unique(y, return_inverse=True)[1]
    pred = np.empty(len(y), dtype=int)
    for i in range(len(y)):
        w = m.w_.copy(); w[i] = 0.0                         # removing sample i with the other weights fixed
        B, _ = m._solve(m.H_, w, m.T_, m.lam_)
        pred[i] = np.argmax(m.H_[i] @ B)
    rec = [(pred[yi == c] == c).mean() for c in range(2)]
    _, cf = m._solve(m.H_, m.w_, m.T_, m.lam_)
    assert np.isclose(m._loo_criterion(yi, cf), np.sqrt(rec[0] * rec[1]), atol=1e-12)


def test_eigen_path_equals_cholesky_loo():
    """Proposition 2: the LOO outputs of the whole lam path from one eigendecomposition equal the per-lam
    Cholesky LOO outputs, and the CS-LOO selection made with the path equals the per-lam selection."""
    from aig_ifrvfl import LOO_LAMBDAS
    X, y = data(n=300, ir=6.0, seed=7)
    m = make_variant("CS-LOO-RVFL", hidden_units=60, random_state=3).fit(X, y)
    chosen = (m.alpha_, m.lam_)
    lams = (1e-3,) + tuple(LOO_LAMBDAS) + (1e3,)
    for lam, F_path in m.loo_path(m.H_, m.w_, m.T_, lams):
        B, cf = m._solve(m.H_, m.w_, m.T_, lam)
        m.Beta_, m.lam_ = B, lam
        assert np.allclose(F_path, m._loo_outputs(m.H_, m.w_, m.T_, cf), atol=1e-7), lam
    yi = np.unique(y, return_inverse=True)[1]
    best = None
    for a in (0.5, 1.0, 2.0):
        for lam in LOO_LAMBDAS:
            r = make_variant("CS-LOO-RVFL", hidden_units=60, random_state=3, loo_select=None, alpha_grid=None,
                             alpha=a, lam=lam).fit(X, y)
            _, cf = r._solve(r.H_, r.w_, r.T_, lam)
            sc = r._loo_criterion(yi, cf)
            if best is None or sc > best[0] + 1e-12:
                best = (sc, a, lam)
    assert chosen == (best[1], best[2]), (chosen, best)


def test_cs_loo_rvfl_and_ablation_specs():
    """The proposed ensemble and every ablation entry build a pipeline whose search space matches its parameters."""
    from aig_ifrvfl import SeedEnsemble, make_cs_loo_rvfl
    from run_experiments import PROPOSED, PROPOSED_MODELS, build_model
    X, y = data(n=200)
    ens = make_cs_loo_rvfl(n_ensemble=3, hidden_units=40, random_state=5).fit(X, y)
    assert isinstance(ens, SeedEnsemble) and len(ens.estimators_) == 3
    assert (ens.predict(X) == y).mean() > 0.7
    for name in PROPOSED_MODELS:
        est, space = build_model(name, 0, PROPOSED_MODELS)
        valid = est.get_params(deep=True)
        assert all(k in valid for k in space), (name, [k for k in space if k not in valid])
    est, space = build_model(PROPOSED, 0, PROPOSED_MODELS)
    est.set_params(**{k: v[0] for k, v in space.items()}).fit(X, y)
    assert len(est[-1].estimators_) == 5


def test_safe_rusboost_falls_back():
    from run_experiments import build_model
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 4)); y = np.r_[np.zeros(114, int), np.ones(6, int)]
    est, _ = build_model("RUSBoost", 0, {})
    est.set_params(clf__estimator__max_depth=1, clf__n_estimators=20).fit(X, y)
    assert set(est.predict(X)) <= {0, 1}


def test_case_study_data_loads():
    """TYLCV case-study files: 450 descriptors aligned with the FASTA sequences, labels from the FASTA headers."""
    from run_case_study import load
    X_tr, y_tr, X_te, y_te, classes = load()
    assert X_tr.shape == (1896, 450) and X_te.shape == (474, 450)
    assert list(np.bincount(y_tr)) == [1706, 190] and list(np.bincount(y_te)) == [439, 35]
    assert np.isfinite(X_tr).all() and np.isfinite(X_te).all()


if __name__ == "__main__":
    import sys
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except Exception as exc:
                fails += 1; print("FAIL", name, type(exc).__name__, exc)
    sys.exit(1 if fails else 0)
