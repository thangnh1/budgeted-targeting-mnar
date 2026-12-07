"""Simulation designs with outcome-dependent tracking.

mu_t(x) = expit(base + 0.5 x0 + t (tau0 + het * x1))
P(R=1|x,t,y) = expit(rho0 + t * rho1 * x1 + gamma_t * y),
gamma_1 = +log G0, gamma_0 = -log G0  =>  true OR(Y,R | x,t) = G0 in both arms
(rectangular model holds with Gamma_true = G0).  Treated users with low x1
(low uplift) lose tracking more; converters in treatment are tracked more,
in control less => complete-case uplift is inflated most where tau is lowest.
"""
import numpy as np
from scipy.special import expit


class TrackingDGP:
    def __init__(self, G0=2.0, het=1.2, d=5, base=-1.0, tau0=0.3,
                 rho0=0.5, rho1=1.5, rho2=0.0, het2=0.0):
        # rho2 < 0: covariate x2 ("privacy propensity") lowers tracking in BOTH arms;
        # het2 > 0: the same users have higher uplift (ranking-reversal design).
        self.rho2, self.het2 = float(rho2), float(het2)
        self.G0, self.het, self.d = float(G0), float(het), int(d)
        self.base, self.tau0, self.rho0, self.rho1 = base, tau0, rho0, rho1
        self.g = {1: np.log(self.G0), 0: -np.log(self.G0)}

    def X(self, n, rng):
        return rng.uniform(-1, 1, size=(n, self.d))

    def mu(self, X, t):
        return expit(self.base + 0.5 * X[:, 0] + t * (self.tau0 + self.het * X[:, 1] + self.het2 * X[:, 2]))

    def rtrack(self, X, t, y):
        return expit(self.rho0 + t * self.rho1 * X[:, 1] + self.rho2 * X[:, 2] + self.g[t] * y)

    def tau(self, X):
        return self.mu(X, 1) - self.mu(X, 0)

    def nuisances(self, X, t):
        """Identified (a_t, c_t)."""
        m = self.mu(X, t)
        r1, r0 = self.rtrack(X, t, 1), self.rtrack(X, t, 0)
        a = m * r1
        c = 1.0 - (m * r1 + (1 - m) * r0)
        return a, c

    def sample(self, n, rng, e1=0.5):
        X = self.X(n, rng)
        T = (rng.uniform(size=n) < e1).astype(int)
        m = np.where(T == 1, self.mu(X, 1), self.mu(X, 0))
        Y = (rng.uniform(size=n) < m).astype(int)
        r = np.where(T == 1, self.rtrack(X, 1, Y), self.rtrack(X, 0, Y))
        R = (rng.uniform(size=n) < r).astype(int)
        return dict(X=X, T=T, R=R, Y=Y * R, e1=np.full(n, e1))  # Y only seen if R=1


class SegmentDGP:
    """Four-segment design. Segments are the quartiles of x0; other features are noise.
    mu0 = 0.15, mu1 = (.38, .21, .245, .05); tracking expit(eta_z + log(G0) y) in both
    arms, with eta = -0.35 (about 55% loss) in the third segment and 2.2 elsewhere."""
    MU1 = np.array([0.38, 0.21, 0.245, 0.05]); ETA = np.array([2.2, 2.2, -0.35, 2.2])

    def __init__(self, G0=2.0, d=5, **_):
        self.G0, self.d = float(G0), int(d)

    def X(self, n, rng):
        return rng.uniform(-1, 1, size=(n, self.d))

    def seg(self, X):
        return np.clip(((X[:, 0] + 1) / 2 * 4).astype(int), 0, 3)

    def mu(self, X, t):
        return self.MU1[self.seg(X)] if t == 1 else np.full(len(X), 0.15)

    def rtrack(self, X, t, y):
        return expit(self.ETA[self.seg(X)] + np.log(self.G0) * y)

    def tau(self, X):
        return self.mu(X, 1) - self.mu(X, 0)

    def nuisances(self, X, t):
        m = self.mu(X, t); r1, r0 = self.rtrack(X, t, 1), self.rtrack(X, t, 0)
        return m * r1, 1.0 - (m * r1 + (1 - m) * r0)

    def sample(self, n, rng, e1=0.5):
        X = self.X(n, rng)
        T = (rng.uniform(size=n) < e1).astype(int)
        m = np.where(T == 1, self.mu(X, 1), self.mu(X, 0))
        Y = (rng.uniform(size=n) < m).astype(int)
        r = np.where(T == 1, self.rtrack(X, 1, Y), self.rtrack(X, 0, Y))
        R = (rng.uniform(size=n) < r).astype(int)
        return dict(X=X, T=T, R=R, Y=Y * R, e1=np.full(n, e1))
