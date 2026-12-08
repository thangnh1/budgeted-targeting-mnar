"""Sharp worst-case advantage of randomized rules in the Oregon data (one half learns, the other evaluates).

For each split and Gamma, on the evaluation half:
  thr_surr   orthogonal estimate of the random-key surrogate theta for the thresholded rule (what Section 4 certifies),
  thr_sharp  sharp worst-case advantage of the same rule as a randomized policy (tie probability 1 - key cutoff),
  rnd        sharp worst-case advantage of the randomized max-min rule of Proposition 1, with assignment
             1 if l > nu, 0 if u < nu and b otherwise, nu learned on the training half,
each with a 95% interval conditional on the learned rule.

    python experiments/oregon_randomized.py --splits 5
"""
import os, sys, json, argparse
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(_v, "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np
from src.oregon import load
from src.bounds import cate_bounds, score_sb, worst_case_value_score
from src.calibrate import calibrate_threshold, apply_rule
from src.learners import Nuisance, crossfit_predict


def sharp_score(p, b, *args):
    """Orthogonal score of the sharp worst-case advantage of a randomized policy p(x) in [0, 1]."""
    side = (p > b).astype(float)
    return (p - b) * worst_case_value_score(side, b, *args) / (side - b)


def rand_rule(l, u, nu, b):
    return np.where(l > nu, 1.0, np.where(u < nu, 0.0, b))


def dual_nu(l, u, b):
    """Smallest nu >= 0 with mean(rand_rule) <= b; the mass is non-increasing in nu, and this nu minimizes the dual."""
    if rand_rule(l, u, 0.0, b).mean() <= b:
        return 0.0
    lo, hi = 0.0, float(l.max()) + 0.01          # at hi nobody is assigned 1, so the mass is at most b
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if rand_rule(l, u, mid, b).mean() > b else (lo, mid)
    return hi


def rule_prob(rule, s):
    """Treatment probability of the calibrated random-key rule at score s (keys are uniform)."""
    if rule["kind"] == "empty":
        return np.zeros(len(s))
    if rule["kind"] == "all_pos":
        return (s > 0).astype(float)
    p = np.where(s > rule["s"], 1.0, np.where(s == rule["s"], 1.0 - rule["key"], 0.0))
    return p * (s > 0)


ap = argparse.ArgumentParser()
ap.add_argument("--outcome", default="ohp"); ap.add_argument("--b", type=float, default=0.3)
ap.add_argument("--splits", type=int, default=5); ap.add_argument("--n-jobs", type=int, default=4)
a = ap.parse_args()
d = load(ROOT, a.outcome); X, T, R, Y = d["X"], d["T"], d["R"], d["Y"]; n = len(T); e = d["e1"]
params = dict(n_jobs=a.n_jobs, n_estimators=300, min_child_samples=200)
ci = lambda v: (float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))))
res = []
for sp in range(a.splits):
    rng = np.random.default_rng(500 + sp); perm = rng.permutation(n); A, B = perm[: n // 2], perm[n // 2:]
    key = rng.uniform(size=n)
    nu_ = Nuisance(params, sp).fit(X[A], T[A], R[A], Y[A]); pA, pB = nu_.predict(X[A]), nu_.predict(X[B])
    a1, c1, a0, c0 = crossfit_predict(X[B], T[B], R[B], Y[B], 2, 900 + sp, params)
    args = (T[B], R[B], Y[B], e[B], a1, c1, a0, c0)
    row = {}
    for G in (1.0, 1.1, 1.2, 1.25, 1.5, 2.0):
        lA, uA = cate_bounds(pA[1][0], pA[1][1], pA[0][0], pA[0][1], G)
        lB, uB = cate_bounds(pB[1][0], pB[1][1], pB[0][0], pB[0][1], G)
        sA, sB = score_sb(lA, uA, a.b), score_sb(lB, uB, a.b)
        rule = calibrate_threshold(sA, key[A], a.b, 0.0)
        pi = apply_rule(rule, sB, key[B]).astype(float)
        p_cell = rule_prob(rule, sB)                                   # fixed by the training half
        nu = dual_nu(lA, uA, a.b)
        p_rnd = rand_rule(lB, uB, nu, a.b)
        out = {}
        for name, v in [("thr_surr", worst_case_value_score(pi, a.b, *args, G)),
                        ("thr_sharp", sharp_score(p_cell, a.b, *args, G)),
                        ("rnd", sharp_score(p_rnd, a.b, *args, G))]:
            m, s = ci(v); out[name] = dict(est=m, se=s, lo=m - 1.96 * s)
        out["rnd_mass"] = float(p_rnd.mean()); out["rnd_share_amb"] = float((p_rnd == a.b).mean()); out["nu"] = float(nu)
        row[str(G)] = out
        print(f"split {sp} G={G}: thr_surr {out['thr_surr']['est']:+.4f} thr_sharp {out['thr_sharp']['est']:+.4f} "
              f"rnd {out['rnd']['est']:+.4f} (lo {out['rnd']['lo']:+.4f}, mass {out['rnd_mass']:.3f}, amb {out['rnd_share_amb']:.2f})", flush=True)
    res.append(row)
json.dump(dict(outcome=a.outcome, b=a.b, splits=res), open(f"{ROOT}/results/oregon_randomized_{a.outcome}.json", "w"), indent=1)
