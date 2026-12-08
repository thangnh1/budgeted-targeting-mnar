"""Where does power go near the frontier? Cert family, Gamma_0 = 2, b = .3, n = 80,000 (Table 1).

Compares the learned procedure (results/B1_full) with oracle scores on the same design:
  oracle V, sigma and h/sigma = sqrt(n_ev) V / sigma;
  oracle-score certification rate with the pointwise critical value z_.92 and with the simultaneous one;
  for the learned procedure: worst-case value of the learned rule (Am_true), mean estimate, s.e. and critical value.

    python experiments/power_decomp.py
"""
import os, sys, json, glob
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np, yaml
from scipy.stats import norm
from src.cost import OracleCoord
from src.calibrate import calibrate_threshold, dkw_eps

CELL, B, G = "cert_G2_n80k", 0.3, 2.0
cfg = {c["id"]: c for c in yaml.safe_load(open(f"{ROOT}/experiments/configs/B1_full.yaml"))["cells"]}
c = cfg[CELL]; n = c.get("n", 80000)
recs = [json.loads(l) for f in glob.glob(f"{ROOT}/results/B1_full/*.jsonl") for l in open(f)]
recs = [r for r in recs if r.get("cell") == CELL and r.get("status") == "ok"]
j = [k for k, co in enumerate(recs[0]["coords"]) if co[0] == B and co[1] == G][0]
M = len(recs[0]["coords"])
th = np.array([r["theta"][j] for r in recs]); se = np.array([r["se"][j] for r in recs])
crit = np.array([r["crit"] for r in recs]); am = np.array([r["Am_true"][j] for r in recs])
n_cal, n_ev = int(0.2 * n), int(0.4 * n)
oc = OracleCoord(c["dgp"], b=B, G=G)
rng = np.random.default_rng(11); hits_pw, hits_sim = [], []
for _ in range(300):
    Dc = oc.dgp.sample(n_cal, rng); s_c, _ = oc.scores(Dc["X"])
    rule = calibrate_threshold(s_c, np.zeros(n_cal), B, dkw_eps(n_cal, M, 0.02))
    De = oc.dgp.sample(n_ev, rng); psi = oc._psi(De, De["X"], rule)
    t, s = psi.mean(), psi.std(ddof=1) / np.sqrt(n_ev)
    hits_pw.append(t - norm.ppf(0.92) * s > 0); hits_sim.append(t - crit.mean() * s > 0)
out = dict(n=n, n_cal=n_cal, n_ev=n_ev, M=M, V=oc.V, sigma=oc.sigma, h_over_sigma=np.sqrt(n_ev) * oc.V / oc.sigma,
           oracle_pointwise=float(np.mean(hits_pw)), oracle_simultaneous=float(np.mean(hits_sim)),
           oracle_formula_pointwise=oc.predicted_power(n_cal, n_ev, M, 0.02, 0.08),
           learned_cert=float(np.mean(th - crit * se > 0)), learned_Am_true=float(am.mean()),
           learned_theta=float(th.mean()), learned_se=float(se.mean()), crit=float(crit.mean()),
           bias_sd=float(np.mean((th - am) / se)), reps=len(recs))
print(json.dumps(out, indent=1))
json.dump(out, open(f"{ROOT}/results/power_decomp.json", "w"), indent=1)
