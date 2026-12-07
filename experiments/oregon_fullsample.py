"""Full-sample two-fold estimate of the worst-case advantage V_b^-(Gamma) of the max-min rule (Oregon, Table 4). Each fold: nuisances fit on the other fold; rule = top-b by s_b (s_b>0, random tie key)
on that fold; orthogonal worst-case score evaluated on that fold.  python3 experiments/oregon_fullsample.py [--outcome ohp --b .3]"""
import os, sys, json, argparse
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(_v, "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np
from src.oregon import load
from src.bounds import cate_bounds, score_sb, worst_case_value_score
from src.learners import Nuisance
ap = argparse.ArgumentParser(); ap.add_argument("--outcome", default="ohp"); ap.add_argument("--b", type=float, default=0.3)
ap.add_argument("--seed", type=int, default=2024); ap.add_argument("--n-jobs", type=int, default=4)
a = ap.parse_args()
d = load(ROOT, a.outcome); X, T, R, Y = d["X"], d["T"], d["R"], d["Y"]; n = len(T); e = float(d["e1"][0])
rng = np.random.default_rng(a.seed); fold = rng.permutation(n) % 2; key = rng.uniform(size=n)
params = dict(n_jobs=a.n_jobs, n_estimators=300, min_child_samples=200)
pred = {}
for k in (0, 1):
    tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
    pred[k] = (te, Nuisance(params, a.seed + k).fit(X[tr], T[tr], R[tr], Y[tr]).predict(X[te]))
out = {}
for G in (1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.5, 2.0):
    psi = np.empty(n); plug = np.empty(n); L_ = np.empty(n); U_ = np.empty(n)
    for k, (te, p) in pred.items():
        (a1, c1), (a0, c0) = p[1], p[0]
        l, u = cate_bounds(a1, c1, a0, c0, G); s = score_sb(l, u, a.b)
        m = min(int(np.floor(a.b * len(te))), int((s > 0).sum()))
        order = np.lexsort((-key[te], -s)); pi = np.zeros(len(te)); pi[order[:m]] = 1
        L_[te], U_[te] = l, u
        plug[te] = pi * s - a.b * u   # plug-in of V_b = E[pi* s_b] - b E[u] (upward-biased: selection on noisy s)
        psi[te] = worst_case_value_score(pi, a.b, T[te], R[te], Y[te], np.full(len(te), e), a1, c1, a0, c0, G)
    # randomized optimum (Prop. prop:rand) via 1-d dual: V_rand = min_{nu>=0} nu*b + E max(-b u, -b nu, (1-b) l - nu)
    nus = np.linspace(0, max(1e-6, float(np.quantile(L_, 0.999)) * (1 - a.b)) + 0.01, 801)
    vr = min(nu * a.b + np.mean(np.maximum.reduce([-a.b * U_, np.full(n, -a.b * nu), (1 - a.b) * L_ - nu])) for nu in nus)
    out[str(G)] = dict(rand_plugin=float(vr), est=float(psi.mean()), se=float(psi.std(ddof=1) / np.sqrt(n)), plugin=float(plug.mean()))
    print(f"Gamma={G}: {psi.mean():+.4f} (se {psi.std(ddof=1)/np.sqrt(n):.4f})", flush=True)
os.makedirs(f"{ROOT}/results/oregon_fullsample", exist_ok=True)
json.dump(dict(outcome=a.outcome, b=a.b, seed=a.seed, n=n, V=out), open(f"{ROOT}/results/oregon_fullsample/{a.outcome}_b{a.b}_s{a.seed}.json", "w"), indent=1)
