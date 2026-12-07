"""Cost of honesty (Theorem 3) with known scores.

Part A: calibration loss for score laws with a known quantile function,
  C_cal = H_s(b) - H_s(U), computed from Q.
Part B: certification power with oracle nuisances on a known design, one grid
  point (b, Gamma), using the pointwise normal critical value.
"""
import numpy as np
from scipy.stats import norm
from .calibrate import calibrate_threshold, apply_rule, dkw_eps
from .bounds import cate_bounds, score_sb, worst_case_value_score
from .dgp import TrackingDGP

# ---------- Part A: score laws (sampler, quantile Q(v), b) ----------
def _mix_gap():
    def samp(n, rng):
        u = rng.uniform(size=n)
        return np.where(rng.uniform(size=n) < 0.5, -0.5 + 0.5 * u, 0.25 + 0.25 * u)
    def Q(v):
        v = np.asarray(v, float)
        return np.where(v < 0.5, -0.5 + v, 0.25 + 0.5 * (v - 0.5))
    return samp, Q


def _abs_density():          # f(x)=4|x| on [-1/2,1/2]
    def Q(v):
        v = np.asarray(v, float)
        return np.where(v < 0.5, -np.sqrt((0.5 - v) / 2), np.sqrt((v - 0.5) / 2))
    def samp(n, rng):
        return Q(rng.uniform(size=n))
    return samp, Q


def _unif(lo, hi):
    return (lambda n, rng: rng.uniform(lo, hi, size=n)), (lambda v: lo + (hi - lo) * np.asarray(v, float))


LAWS = {
    "R1_smooth_pos": (_unif(-0.5, 1.0), 0.3),   # cutoff Q(.7)=0.55, lambda=0.55
    "R2_gap": (_mix_gap(), 0.5),                 # lambda_remove=1/4, lambda_add=0
    "R3_density0": (_unif(-0.7, 0.3), 0.3),      # P(s>0)=b, f(0)=1 => h^2/2
    "R3p_abs": (_abs_density(), 0.5),            # => h^{3/2}
    "R4_slack": (_unif(-0.9, 0.1), 0.3),         # P(s>0)=0.1 < b => 0
}


def H(Q, r, grid=200001):
    """H_s(r) = int_{1-r}^1 [Q(v)]_+ dv (numerical)."""
    if r <= 0:
        return 0.0
    v = np.linspace(1 - r, 1, grid)
    return float(np.trapz(np.clip(Q(v), 0, None), v))


def delta_s(Q, b, h):
    return H(Q, b) - H(Q, max(b - h, 0.0))


def calib_loss_rep(law, n_cal, M, delta, rng):
    """One calibration draw; returns (removed scaled mass m, C_cal)."""
    (samp, Q), b = LAWS[law]
    s = samp(n_cal, rng); k = rng.uniform(size=n_cal)
    eps = dkw_eps(n_cal, M, delta)
    rule = calibrate_threshold(s, k, b, eps)
    if rule["kind"] == "empty":
        U = 0.0
    elif rule["kind"] == "all_pos":
        U = float(np.mean(Q(np.linspace(0, 1, 200001)) > 0))      # P(s>0)
    else:  # population mass of {s > t} (ties have prob 0 for continuous laws)
        t = rule["s"]
        v = np.linspace(0, 1, 200001)
        U = float(np.mean(Q(v) > t)) if t > 0 else float(np.mean(Q(v) > 0))
    C = H(Q, b) - H(Q, U)
    return np.sqrt(n_cal) * (b - U), C


def limit_law(law, M, delta, nsim=200000, rng=None):
    """Draws of phi_b(a - Z) with Z ~ N(0, b(1-b)), slopes from H."""
    (samp, Q), b = LAWS[law]
    rng = np.random.default_rng(rng)
    a = np.sqrt(np.log(2 * M / delta) / 2)
    p = 1 - b
    lam_rem = max(float(Q(p + 1e-9)), 0.0); lam_add = max(float(Q(p - 1e-9)), 0.0)
    m = a - rng.normal(0, np.sqrt(b * (1 - b)), nsim)
    # clipping at P(s>0): mass cannot exceed P(s>0)
    pos = float(np.mean(Q(np.linspace(0, 1, 200001)) > 0))
    return np.where(m >= 0, lam_rem * m, lam_add * m), lam_rem, lam_add, pos


# ---------- Part B: power with oracle score ----------
class OracleCoord:
    def __init__(self, dgp_kw, b, G, nref=1_000_000, seed=777):
        self.dgp = TrackingDGP(**dgp_kw); self.b, self.G = b, G
        X = self.dgp.X(nref, np.random.default_rng(seed))
        a1, c1 = self.dgp.nuisances(X, 1); a0, c0 = self.dgp.nuisances(X, 0)
        l, u = cate_bounds(a1, c1, a0, c0, G)
        self.s_ref = score_sb(l, u, b); self.l, self.u = l, u
        srt = np.sort(self.s_ref)[::-1]; k = int(b * nref)
        self.V = float(np.clip(srt[:k], 0, None).sum() / nref - b * u.mean())
        self.kappa = max(float(srt[k - 1]), 0.0)          # lambda_b (smooth case)
        pi = self.s_ref >= srt[k - 1]
        # sigma of psi at oracle policy, estimated on a fresh sample
        D = self.dgp.sample(400000, np.random.default_rng(seed + 1))
        psi = self._psi(D, D["X"])
        self.sigma = float(psi.std())

    def scores(self, X):
        a1, c1 = self.dgp.nuisances(X, 1); a0, c0 = self.dgp.nuisances(X, 0)
        return score_sb(*cate_bounds(a1, c1, a0, c0, self.G), self.b), (a1, c1, a0, c0)

    def _psi(self, D, X, rule=None):
        s, (a1, c1, a0, c0) = self.scores(X)
        if rule is None:
            pi = s >= np.quantile(self.s_ref, 1 - self.b)
        else:
            pi = apply_rule(rule, s, np.zeros(len(s)))
        return worst_case_value_score(pi, self.b, D["T"], D["R"], D["Y"], D["e1"], a1, c1, a0, c0, self.G)

    def Aminus(self, rule):
        pi = apply_rule(rule, self.s_ref, np.zeros(len(self.s_ref))).astype(float)
        return float(np.mean((pi - self.b) * np.where(pi > 0, self.l, self.u)))

    def rep(self, n_cal, n_ev, M, delta, alpha, rng):
        Dc = self.dgp.sample(n_cal, rng)
        s_c, _ = self.scores(Dc["X"])
        rule = calibrate_threshold(s_c, np.zeros(n_cal), self.b, dkw_eps(n_cal, M, delta))
        De = self.dgp.sample(n_ev, rng)
        psi = self._psi(De, De["X"], rule)
        th, se = psi.mean(), psi.std(ddof=1) / np.sqrt(n_ev)
        cert = th - norm.ppf(1 - alpha) * se > 0
        return dict(cert=bool(cert), Ccal=self.V - self.Aminus(rule), theta=float(th), se=float(se))

    def predicted_power(self, n_cal, n_ev, M, delta, alpha):
        a = np.sqrt(np.log(2 * M / delta) / 2); rho = n_ev / n_cal
        h = np.sqrt(n_ev) * self.V; lam = self.kappa; zc = norm.ppf(1 - alpha); b = self.b
        return float(norm.cdf((h - lam * a * np.sqrt(rho) - zc * self.sigma) /
                              np.sqrt(self.sigma ** 2 + lam ** 2 * rho * b * (1 - b))))
