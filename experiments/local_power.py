"""Power under local alternatives (Theorem 3(e)) with oracle scores.

Design: cert family with G0 = 1 (so every tested Gamma_n >= G0), b = .3. For n in {10k, 40k, 160k}
(equal calibration and evaluation samples) and c in {1, 2, 3}, choose Gamma_n by bisection so that
V_.3(Gamma_n) = c * sigma_star / sqrt(n_ev), where sigma_star is the oracle score s.d. at Gamma*(.3).
Each cell: 300 replications, DKW slack with M = 28 and delta = .02, pointwise critical value z_.92.

    python experiments/local_power.py
"""
import os, sys, json, time
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(_v, "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np
from scipy.stats import norm
from src.cost import OracleCoord
from src.oracle import oracle_V
from src.dgp import TrackingDGP
from src.calibrate import calibrate_threshold, dkw_eps

DGP = dict(G0=1.0, het=1.2, rho0=0.5, rho1=1.5); B, M, DELTA, ALPHA_EV, REPS = 0.3, 28, 0.02, 0.08, 300
dgp = TrackingDGP(**DGP); Xref = dgp.X(1_000_000, np.random.default_rng(31))
V = lambda G: oracle_V(dgp, Xref, B, G)


def solve(target, lo=1.0, hi=20.0):
    for _ in range(50):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if V(mid) > target else (lo, mid)
    return np.sqrt(lo * hi)


gstar = solve(0.0); sig_star = OracleCoord(DGP, b=B, G=gstar).sigma
print(f"Gamma*={gstar:.3f} sigma*={sig_star:.4f}", flush=True)
rng = np.random.default_rng(2027); out = []
for N in (10_000, 40_000, 160_000):
    ncal = nev = N // 2
    for c in (1, 2, 3):
        t0 = time.time(); Gn = solve(c * sig_star / np.sqrt(nev)); oc = OracleCoord(DGP, b=B, G=Gn)
        hits = []
        for _ in range(REPS):
            Dc = oc.dgp.sample(ncal, rng); s_c, _ = oc.scores(Dc["X"])
            rule = calibrate_threshold(s_c, np.zeros(ncal), B, dkw_eps(ncal, M, DELTA))
            De = oc.dgp.sample(nev, rng); psi = oc._psi(De, De["X"], rule)
            hits.append(psi.mean() - norm.ppf(1 - ALPHA_EV) * psi.std(ddof=1) / np.sqrt(nev) > 0)
        pw = float(np.mean(hits)); pred = oc.predicted_power(ncal, nev, M, DELTA, ALPHA_EV)
        out.append(dict(N=N, c=c, Gamma_n=Gn, V=oc.V, h=float(np.sqrt(nev) * oc.V), sigma=oc.sigma, power=pw,
                        power_se=float(np.sqrt(pw * (1 - pw) / REPS)), pred=pred))
        print(f"N={N} c={c} Gamma_n={Gn:.3f} h/sigma={np.sqrt(nev) * oc.V / oc.sigma:.2f} power={pw:.3f} pred={pred:.3f} ({time.time() - t0:.0f}s)", flush=True)
json.dump(dict(design=DGP, gamma_star=gstar, sigma_star=sig_star, cells=out), open(f"{ROOT}/results/local_power.json", "w"), indent=1)
