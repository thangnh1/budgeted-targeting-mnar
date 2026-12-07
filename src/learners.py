"""Nuisance learners: per arm, c_t = P(R=0|x,t) and q_t = P(Y=1|R=1,x,t);
a_t = q_t (1 - c_t).  LightGBM, single-threaded by default."""
import warnings
import numpy as np
import lightgbm as lgb

warnings.filterwarnings("ignore", message="X does not have valid feature names")

LGB_PARAMS = dict(n_estimators=200, learning_rate=0.05, num_leaves=15,
                  min_child_samples=50, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.9, verbose=-1, n_jobs=1)
TRACK_FLOOR = 0.05   # 1 - c >= floor (projection, assumption A2)
Q_CLIP = 1e-4


def _fit_prob(X, y, params, seed):
    if y.min() == y.max():                       # degenerate: constant prob
        p = float(y.mean())
        return lambda Z: np.full(len(Z), p)
    m = lgb.LGBMClassifier(random_state=seed, **params)
    m.fit(X, y)
    return lambda Z: m.predict_proba(Z)[:, 1]


class Nuisance:
    def __init__(self, params=None, seed=0):
        self.params = dict(LGB_PARAMS, **(params or {}))
        self.seed = seed

    def fit(self, X, T, R, Y):
        self.f = {}
        for t in (0, 1):
            it = T == t
            fc = _fit_prob(X[it], (1 - R[it]), self.params, self.seed + t)
            ir = it & (R == 1)
            fq = _fit_prob(X[ir], Y[ir], self.params, self.seed + 10 + t)
            self.f[t] = (fc, fq)
        return self

    def predict(self, X):
        out = {}
        for t in (0, 1):
            fc, fq = self.f[t]
            c = np.clip(fc(X), 0.0, 1.0 - TRACK_FLOOR)
            q = np.clip(fq(X), Q_CLIP, 1 - Q_CLIP)
            out[t] = (q * (1 - c), c)        # (a_t, c_t)
        return out


class LogitNuisance(Nuisance):
    """Same interface as Nuisance, with L2-regularized logistic regressions on standardized X."""

    def __init__(self, C=1.0, seed=0):
        self.C, self.seed = C, seed

    def fit(self, X, T, R, Y):
        from sklearn.linear_model import LogisticRegression
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12
        Z = (X - self.mu) / self.sd

        def fit1(z, y):
            if y.min() == y.max():
                p = float(y.mean())
                return lambda W: np.full(len(W), p)
            m = LogisticRegression(C=self.C, max_iter=2000).fit(z, y)
            return lambda W: m.predict_proba(W)[:, 1]

        self.f = {}
        for t in (0, 1):
            it = T == t; ir = it & (R == 1)
            fc, fq = fit1(Z[it], 1 - R[it]), fit1(Z[ir], Y[ir])
            self.f[t] = (lambda W, fc=fc: fc((W - self.mu) / self.sd), lambda W, fq=fq: fq((W - self.mu) / self.sd))
        return self


def crossfit_predict(X, T, R, Y, K, seed, params=None):
    """K-fold cross-fitted (a_t, c_t) on the same sample."""
    n = len(X)
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, K, size=n)
    a1, c1, a0, c0 = (np.empty(n) for _ in range(4))
    for k in range(K):
        tr, te = fold != k, fold == k
        nu = Nuisance(params, seed + 100 * k).fit(X[tr], T[tr], R[tr], Y[tr])
        p = nu.predict(X[te])
        a1[te], c1[te] = p[1]
        a0[te], c0[te] = p[0]
    return a1, c1, a0, c0
