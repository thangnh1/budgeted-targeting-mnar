"""Full-sample estimates of worst-case advantages in the Oregon data (Table 4).

Two-fold cross-fitting: in each fold the nuisances are fitted on the other fold, the max-min rule
treats the top-b units by s_b (s_b > 0, random tie key), and we record
  est          orthogonal-score estimate of the learned rule's worst-case advantage,
  plugin       plug-in of the Theorem 1(a) formula, mean(pi * s_b - b * u), ties split at random,
  rand_plugin  plug-in of the randomized value via its dual (Proposition 1).

    python experiments/oregon_fullsample.py --seed 0                 # one fold assignment
    python experiments/oregon_fullsample.py --seed 0 --learner logit # logistic nuisances
"""
import os, sys, json, argparse
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(_v, "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np
from src.oregon import load, design
from src.bounds import cate_bounds, score_sb, worst_case_value_score
from src.learners import Nuisance, LogitNuisance

GAMMAS = (1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.5, 2.0)


def rand_value(L, U, b):
    """V_b^rand = min_{nu >= 0} nu b + E max(-b u, -b nu, (1 - b) l - nu), on a grid of nu."""
    nus = np.linspace(0, max(1e-6, float(np.quantile(L, 0.999)) * (1 - b)) + 0.01, 801)
    return min(nu * b + np.mean(np.maximum.reduce([-b * U, np.full(len(L), -b * nu), (1 - b) * L - nu])) for nu in nus)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outcome", default="ohp"); ap.add_argument("--b", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--learner", choices=["lgbm", "logit"], default="lgbm")
    a = ap.parse_args()
    d = load(ROOT, a.outcome); X, T, R, Y = d["X"], d["T"], d["R"], d["Y"]; n = len(T); e = float(d["e1"][0])
    rng = np.random.default_rng(a.seed)
    fold = rng.permutation(n) % 2; key = rng.uniform(size=n)
    if a.learner == "logit":
        Xf = design(X)[0]
        make = lambda k: LogitNuisance(seed=a.seed + k)
    else:
        Xf = X
        make = lambda k: Nuisance(dict(n_jobs=a.n_jobs, n_estimators=300, min_child_samples=200), a.seed + k)
    pred = {}
    for k in (0, 1):
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        pred[k] = (te, make(k).fit(Xf[tr], T[tr], R[tr], Y[tr]).predict(Xf[te]))
    out = {}
    for G in GAMMAS:
        psi, plug, L_, U_ = (np.empty(n) for _ in range(4))
        for k, (te, p) in pred.items():
            (a1, c1), (a0, c0) = p[1], p[0]
            l, u = cate_bounds(a1, c1, a0, c0, G); s = score_sb(l, u, a.b)
            m = min(int(np.floor(a.b * len(te))), int((s > 0).sum()))
            order = np.lexsort((-key[te], -s)); pi = np.zeros(len(te)); pi[order[:m]] = 1
            L_[te], U_[te] = l, u
            plug[te] = pi * s - a.b * u
            psi[te] = worst_case_value_score(pi, a.b, T[te], R[te], Y[te], np.full(len(te), e), a1, c1, a0, c0, G)
        out[str(G)] = dict(est=float(psi.mean()), se=float(psi.std(ddof=1) / np.sqrt(n)),
                           plugin=float(plug.mean()), rand_plugin=float(rand_value(L_, U_, a.b)))
        print(f"Gamma={G}: est {psi.mean():+.4f} (se {psi.std(ddof=1) / np.sqrt(n):.4f})  plugin {plug.mean():+.4f}  "
              f"rand {out[str(G)]['rand_plugin']:+.4f}", flush=True)
    tag = "" if a.learner == "lgbm" else "_logit"
    od = f"{ROOT}/results/oregon_fullsample{tag}"; os.makedirs(od, exist_ok=True)
    json.dump(dict(outcome=a.outcome, b=a.b, seed=a.seed, learner=a.learner, n=n, V=out),
              open(f"{od}/{a.outcome}_b{a.b}_s{a.seed}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
