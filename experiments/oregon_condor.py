"""Conditional response-outcome odds ratios in the Oregon data, using the complete outcome.

For each outcome and arm, fit logit P(R = 1 | Y, X) by maximum likelihood:
  (i)  R ~ Y + X           -> a constant conditional odds ratio exp(beta_Y) with 95% CI;
  (ii) R ~ Y * X           -> an odds ratio that varies with x; we report quantiles of
                              max{OR(x), 1/OR(x)} over the sample (descriptive only).
These are model-based summaries, not estimates of Gamma_true = ess sup_{x,t} max{OR, 1/OR}.

    python experiments/oregon_condor.py
"""
import json, os, sys
import numpy as np
import statsmodels.api as sm
from scipy.stats import chi2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from src.oregon import load, design


out = {}
for oc in ["ohp", "snap", "ed"]:
    d = load(ROOT, oc); Z, names = design(d["X"]); T, R, Y = d["T"], d["R"], d["Yfull"]
    out[oc] = {}
    for t in (0, 1):
        i = T == t; z, r, y = Z[i], R[i], Y[i].astype(float)
        m1 = sm.Logit(r, sm.add_constant(np.column_stack([y, z]))).fit(disp=0)
        b, se = m1.params[1], m1.bse[1]
        m2 = sm.Logit(r, sm.add_constant(np.column_stack([y, z, y[:, None] * z]))).fit(disp=0, maxiter=200)
        logor = m2.params[1] + z.dot(m2.params[2 + z.shape[1]:])
        dep = np.exp(np.abs(logor))
        out[oc][t] = dict(n=int(i.sum()), OR=float(np.exp(b)), lo=float(np.exp(b - 1.96 * se)), hi=float(np.exp(b + 1.96 * se)),
                          dep_q=[float(np.quantile(dep, q)) for q in (.5, .9, .99)], dep_max=float(dep.max()),
                          lr_p=float(1 - chi2.cdf(2 * (m2.llf - m1.llf), z.shape[1])))
        o = out[oc][t]
        print(f"{oc:4s} T={t} n={o['n']:6d}  OR={o['OR']:.3f} [{o['lo']:.3f},{o['hi']:.3f}]  "
              f"max(OR,1/OR) over x: median {o['dep_q'][0]:.2f} p90 {o['dep_q'][1]:.2f} p99 {o['dep_q'][2]:.2f} max {o['dep_max']:.2f}  "
              f"interaction LR p={o['lr_p']:.3f}", flush=True)
os.makedirs(f"{ROOT}/results", exist_ok=True)
json.dump(out, open(f"{ROOT}/results/oregon_condor.json", "w"), indent=1)
