"""Conditional confidence intervals for a learned Oregon rule (one random half learns, the other evaluates).

Half A: fit nuisances, compute s_b, fix the rule as the top-b units by s_b (s_b > 0, random tie key).
Half B: apply the fixed rule, cross-fit the evaluation nuisances (K = 2) and report the orthogonal estimate of
its worst-case advantage with a 95% interval. The interval is conditional on the rule learned on half A.

    python experiments/oregon_halfsplit.py --splits 5
"""
import os, sys, json, argparse
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(_v, "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np
from src.oregon import load
from src.bounds import cate_bounds, score_sb, worst_case_value_score
from src.calibrate import calibrate_threshold, apply_rule
from src.learners import Nuisance, crossfit_predict

ap = argparse.ArgumentParser()
ap.add_argument("--outcome", default="ohp"); ap.add_argument("--b", type=float, default=0.3)
ap.add_argument("--splits", type=int, default=5); ap.add_argument("--n-jobs", type=int, default=4)
a = ap.parse_args()
d = load(ROOT, a.outcome); X, T, R, Y = d["X"], d["T"], d["R"], d["Y"]; n = len(T); e = float(d["e1"][0])
params = dict(n_jobs=a.n_jobs, n_estimators=300, min_child_samples=200)
res = []
for sp in range(a.splits):
    rng = np.random.default_rng(500 + sp); perm = rng.permutation(n); A, B = perm[: n // 2], perm[n // 2:]
    key = rng.uniform(size=n)
    nu = Nuisance(params, sp).fit(X[A], T[A], R[A], Y[A]); pA, pB = nu.predict(X[A]), nu.predict(X[B])
    a1, c1, a0, c0 = crossfit_predict(X[B], T[B], R[B], Y[B], 2, 900 + sp, params)
    row = {}
    for G in (1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.5):
        s_of = lambda p: score_sb(*cate_bounds(p[1][0], p[1][1], p[0][0], p[0][1], G), a.b)
        rule = calibrate_threshold(s_of(pA), key[A], a.b, 0.0)
        pi = apply_rule(rule, s_of(pB), key[B])
        psi = worst_case_value_score(pi, a.b, T[B], R[B], Y[B], np.full(len(B), e), a1, c1, a0, c0, G)
        th, se = float(psi.mean()), float(psi.std(ddof=1) / np.sqrt(len(B)))
        row[str(G)] = dict(est=th, se=se, lo=th - 1.96 * se, hi=th + 1.96 * se, mass=float(pi.mean()))
        print(f"split {sp} Gamma={G}: {th:+.4f} [{th - 1.96 * se:+.4f}, {th + 1.96 * se:+.4f}] mass {pi.mean():.3f}", flush=True)
    res.append(row)
json.dump(dict(outcome=a.outcome, b=a.b, splits=res), open(f"{ROOT}/results/oregon_halfsplit_{a.outcome}.json", "w"), indent=1)
