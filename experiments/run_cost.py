"""Cost-of-honesty experiments (Section 6.3).  python experiments/run_cost.py"""
import json, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.cost import LAWS, delta_s, calib_loss_rep, limit_law, OracleCoord
M, DELTA, ALPHA_EV = 28, 0.02, 0.08
out = os.path.join(ROOT, "results", "B3"); os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(2026)

# Part A1: regime slopes
A1 = {}
for law in LAWS:
    (samp, Q), b = LAWS[law]
    hs = np.geomspace(0.002, 0.05, 8)
    d = [delta_s(Q, b, h) for h in hs]
    A1[law] = dict(h=hs.tolist(), delta=d)
# Part A2: limit law vs simulation, n_cal grid
A2 = {}
for law in LAWS:
    lim, lr, la, pos = limit_law(law, M, DELTA, rng=1)
    A2[law] = dict(lambda_remove=lr, lambda_add=la, P_pos=pos,
                   limit=dict(mean=float(lim.mean()), sd=float(lim.std()), p0=float(np.mean(lim <= 1e-12)),
                              q=np.quantile(lim, [.05, .25, .5, .75, .95]).tolist()), sim={})
    for n in [2000, 8000, 32000]:
        sims = np.array([calib_loss_rep(law, n, M, DELTA, rng)[1] for _ in range(2000)]) * np.sqrt(n)
        A2[law]["sim"][n] = dict(mean=float(sims.mean()), sd=float(sims.std()), p0=float(np.mean(sims <= 1e-9)),
                                 q=np.quantile(sims, [.05, .25, .5, .75, .95]).tolist())
    print("A2", law, {n: round(v["mean"], 3) for n, v in A2[law]["sim"].items()}, "limit", round(A2[law]["limit"]["mean"], 3), flush=True)
json.dump(dict(A1=A1, A2=A2), open(os.path.join(out, "partA.json"), "w"), indent=1)

# Part B: power vs local formula; rho sweep at fixed N
dgp = dict(G0=2.0, het=1.2, rho0=0.5, rho1=1.5)
B = []
for G in [1.75, 2.0, 2.2]:
    oc = OracleCoord(dgp, b=0.3, G=G)
    for N in [5000, 10000, 20000, 40000, 80000]:
        for rho in [0.5, 1.0, 2.0, 3.0, 4.0]:
            ncal = int(N / (1 + rho)); nev = N - ncal
            t = time.time()
            R = [oc.rep(ncal, nev, M, DELTA, ALPHA_EV, rng) for _ in range(1000)]
            pw = float(np.mean([r["cert"] for r in R]))
            B.append(dict(G=G, N=N, rho=rho, n_cal=ncal, n_ev=nev, V=oc.V, lam=oc.kappa, sigma=oc.sigma,
                          power=pw, power_se=float(np.sqrt(pw * (1 - pw) / 1000)),
                          pred=oc.predicted_power(ncal, nev, M, DELTA, ALPHA_EV),
                          Ccal_scaled=float(np.mean([r["Ccal"] for r in R]) * np.sqrt(nev))))
            print("B", G, N, rho, "power=%.3f pred=%.3f (%.0fs)" % (pw, B[-1]["pred"], time.time() - t), flush=True)
    json.dump(B, open(os.path.join(out, "partB.json"), "w"), indent=1)
print("DONE B3")
