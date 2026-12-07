import numpy as np
from src.bounds import L, U, dL, dU, cate_bounds, partials, worst_case_value_score, mu_bounds
from src.calibrate import calibrate_threshold, apply_rule, tie_key, dkw_eps
from src.dgp import TrackingDGP
from src.certify import simultaneous_lcb


def test_gamma_one_and_inf():
    q = np.linspace(0.01, 0.99, 50)
    assert np.allclose(L(q, 1.0), q) and np.allclose(U(q, 1.0), q)
    assert np.allclose(L(q, np.inf), 0) and np.allclose(U(q, np.inf), 1)


def test_monotone_in_gamma():
    q = np.linspace(0.01, 0.99, 50)
    for g1, g2 in [(1, 1.5), (1.5, 3), (3, 50)]:
        assert np.all(L(q, g2) <= L(q, g1) + 1e-12) and np.all(U(q, g2) >= U(q, g1) - 1e-12)


def test_odds_ratio_exact():
    q = np.linspace(0.05, 0.95, 20); G = 2.5
    odds = lambda p: p / (1 - p)
    assert np.allclose(odds(U(q, G)) / odds(q), G) and np.allclose(odds(q) / odds(L(q, G)), G)


def test_derivatives_fd():
    q = np.linspace(0.05, 0.95, 20); G = 2.0; h = 1e-6
    assert np.allclose((L(q + h, G) - L(q - h, G)) / (2 * h), dL(q, G), atol=1e-5)
    assert np.allclose((U(q + h, G) - U(q - h, G)) / (2 * h), dU(q, G), atol=1e-5)


def test_partials_fd():
    rng = np.random.default_rng(0)
    a = rng.uniform(0.05, 0.3, 30); c = rng.uniform(0.05, 0.5, 30); G = 1.7; h = 1e-6
    for upper, idx in [(False, 0), (True, 1)]:
        da, dc = partials(a, c, G, upper)
        fa = (mu_bounds(a + h, c, G)[idx] - mu_bounds(a - h, c, G)[idx]) / (2 * h)
        fc = (mu_bounds(a, c + h, G)[idx] - mu_bounds(a, c - h, G)[idx]) / (2 * h)
        assert np.allclose(da, fa, atol=1e-5) and np.allclose(dc, fc, atol=1e-5)


def test_true_mu_inside_bounds_when_gamma_ge_G0():
    rng = np.random.default_rng(1)
    for G0 in [1.0, 1.5, 3.0]:
        dgp = TrackingDGP(G0=G0); X = dgp.X(5000, rng)
        for t in (0, 1):
            a, c = dgp.nuisances(X, t)
            lo, hi = mu_bounds(a, c, G0 * 1.0000001)
            m = dgp.mu(X, t)
            assert np.all(lo <= m + 1e-9) and np.all(m <= hi + 1e-9)
            lo, hi = mu_bounds(a, c, G0)          # sharp: true mu attains a bound
            if G0 > 1:
                assert np.min(np.minimum(abs(m - lo), abs(m - hi))) < 1e-9


def test_score_unbiased_with_true_nuisances():
    rng = np.random.default_rng(2)
    dgp = TrackingDGP(G0=2.0); b, G = 0.3, 1.5
    Xb = dgp.X(400000, rng)
    a1, c1 = dgp.nuisances(Xb, 1); a0, c0 = dgp.nuisances(Xb, 0)
    pi = Xb[:, 1] > 0.2
    l, u = cate_bounds(a1, c1, a0, c0, G)
    target = np.mean((pi - b) * np.where(pi, l, u))
    D = dgp.sample(400000, rng)
    A1, C1 = dgp.nuisances(D["X"], 1); A0, C0 = dgp.nuisances(D["X"], 0)
    psi = worst_case_value_score(D["X"][:, 1] > 0.2, b, D["T"], D["R"], D["Y"], D["e1"], A1, C1, A0, C0, G)
    assert abs(psi.mean() - target) < 4 * psi.std() / np.sqrt(len(psi))


def test_score_orthogonal_second_order():
    """Population (conditional-expectation) bias from perturbed nuisances is 2nd order."""
    rng = np.random.default_rng(3)
    dgp = TrackingDGP(G0=2.0); b, G = 0.2, 2.0
    X = dgp.X(50000, rng); n = len(X)
    A1, C1 = dgp.nuisances(X, 1); A0, C0 = dgp.nuisances(X, 0)
    pi = X[:, 1] > 0; e = np.full(n, 0.5)
    def popmean(a1, c1, a0, c0):
        v = 0.0
        for t, (RY, R) in [(1, (A1, 1 - C1)), (0, (A0, 1 - C0))]:
            T = np.full(n, t)
            # psi is linear in (RY, R): plugging conditional means gives E[psi|X,T]
            v += 0.5 * _psi_lin(pi, b, T, R, RY, e, a1, c1, a0, c0, G).mean()
        return v
    base = popmean(A1, C1, A0, C0)
    errs = []
    for h in [0.04, 0.02, 0.01]:
        p = h * np.sin(3 * X[:, 0])
        errs.append(abs(popmean(A1 * (1 + p), C1 * (1 + p), A0 * (1 - p), C0 * (1 + p)) - base))
    assert errs[1] / errs[2] > 3.0 and errs[0] / errs[1] > 3.0   # ratio ~4 => quadratic


def _psi_lin(pi, b, T, R, RY, e, a1, c1, a0, c0, G):
    """Same as worst_case_value_score but RY passed directly (allows E[RY|X,T])."""
    from src.bounds import partials
    m1l, m1u = mu_bounds(a1, c1, G); m0l, m0u = mu_bounds(a0, c0, G)
    pi = pi.astype(float)
    tau_w = np.where(pi == 1, m1l - m0u, m1u - m0l)
    da1l, dc1l = partials(a1, c1, G, False); da1u, dc1u = partials(a1, c1, G, True)
    da0l, dc0l = partials(a0, c0, G, False); da0u, dc0u = partials(a0, c0, G, True)
    da1 = np.where(pi == 1, da1l, da1u); dc1 = np.where(pi == 1, dc1l, dc1u)
    da0 = np.where(pi == 1, da0u, da0l); dc0 = np.where(pi == 1, dc0u, dc0l)
    c1r = (T == 1) / e * (da1 * (RY - a1) + dc1 * ((1 - R) - c1))
    c0r = (T == 0) / (1 - e) * (da0 * (RY - a0) + dc0 * ((1 - R) - c0))
    return (pi - b) * (tau_w + c1r - c0r)


def test_calibration_branches():
    s = np.array([3., 2., 1., -1., -2.]); k = np.linspace(.1, .9, 5)
    assert calibrate_threshold(s, k, 0.05, 0.1)["kind"] == "empty"
    r = calibrate_threshold(s, k, 1.0, 0.0)               # kmax=5 >= 3 positives
    assert r["kind"] == "all_pos" and apply_rule(r, s, k).sum() == 3
    r = calibrate_threshold(s, k, 0.4, 0.0)               # kmax=2
    assert r["kind"] == "thr" and apply_rule(r, s, k).sum() == 2


def test_calibration_ties_respected():
    s = np.ones(10); k = np.arange(10) / 10.0
    r = calibrate_threshold(s, k, 0.3, 0.0)
    assert apply_rule(r, s, k).sum() == 3


def test_budget_feasible_dkw():
    rng = np.random.default_rng(4); viol = 0; reps = 300
    for _ in range(reps):
        s = rng.normal(size=2000); k = rng.uniform(size=2000)
        eps = dkw_eps(2000, 28, 0.02)
        r = calibrate_threshold(s, k, 0.3, eps)
        sb = rng.normal(size=200000); kb = rng.uniform(size=200000)
        viol += apply_rule(r, sb, kb).mean() > 0.3
    assert viol / reps <= 0.02 + 0.01


def test_lcb_coverage():
    rng = np.random.default_rng(5); miss = 0; reps = 300
    for _ in range(reps):
        psi = rng.normal(size=(1000, 10)) + np.arange(10) * 0.0
        th, se, lcb, c, v = simultaneous_lcb(psi, 0.1, 500, rng)
        miss += np.any(lcb > 0)
    assert miss / reps < 0.1 + 0.04
