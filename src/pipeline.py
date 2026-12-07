"""One replication of the full honest-certification pipeline (Theorem 2)
on a known DGP, plus naive baselines and oracle truth for evaluation."""
import numpy as np
from .bounds import cate_bounds, score_sb, worst_case_value_score
from .calibrate import tie_key, dkw_eps, calibrate_threshold, apply_rule
from .certify import simultaneous_lcb
from .learners import Nuisance, crossfit_predict
from .dgp import TrackingDGP, SegmentDGP

B_GRID = [0.1, 0.2, 0.3, 0.5]
G_GRID = [1.0, 1.1, 1.25, 1.5, 2.0, 3.0, np.inf]


def _split(n, rng, fr=(0.4, 0.2, 0.4)):
    idx = rng.permutation(n)
    n1, n2 = int(fr[0] * n), int((fr[0] + fr[1]) * n)
    return idx[:n1], idx[n1:n2], idx[n2:]


def _sub(D, ix):
    return {k: v[ix] for k, v in D.items()}


def run_rep(cell, seed, Xbig, alpha=0.1, delta=0.02, K=2, B=1000,
            b_grid=B_GRID, g_grid=G_GRID, lgb_params=None, variant="full"):
    """variant: full | no_dkw (eps=0) | rank_l (score = lower CATE bound) | oracle_ev (true eval nuisances)"""
    rng = np.random.default_rng(seed)
    dgp = (SegmentDGP if cell.get("dgp_class") == "segment" else TrackingDGP)(**cell["dgp"])
    D = dgp.sample(cell["n"], rng)
    itr, ical, iev = _split(cell["n"], rng)
    Dtr, Dcal, Dev = _sub(D, itr), _sub(D, ical), _sub(D, iev)
    alpha_ev = alpha - delta
    coords = [(b, G) for b in b_grid for G in g_grid]
    M = len(coords)
    eps = 0.0 if variant == "no_dkw" else dkw_eps(len(ical), M, delta)

    # D_tr: nuisance for scores
    nu = Nuisance(lgb_params, seed % 100000).fit(Dtr["X"], Dtr["T"], Dtr["R"], Dtr["Y"])
    pc, pe, pb = nu.predict(Dcal["X"]), nu.predict(Dev["X"]), nu.predict(Xbig)
    kc, ke, kb = tie_key(Dcal["X"]), tie_key(Dev["X"]), tie_key(Xbig)

    # D_ev: cross-fitted nuisances for evaluation
    if variant == "oracle_ev":   # coverage audit: true nuisances in the evaluation score
        a1, c1 = dgp.nuisances(Dev["X"], 1); a0, c0 = dgp.nuisances(Dev["X"], 0)
    else:
        a1, c1, a0, c0 = crossfit_predict(Dev["X"], Dev["T"], Dev["R"], Dev["Y"], K,
                                          seed % 100000 + 7, lgb_params)
    # truth on Xbig
    ta1, tc1 = dgp.nuisances(Xbig, 1)
    ta0, tc0 = dgp.nuisances(Xbig, 0)
    tau = dgp.tau(Xbig)

    psi = np.empty((len(iev), M))
    out = {k: [] for k in ["rule", "mass", "A_true", "Am_true"]}
    for j, (b, G) in enumerate(coords):
        def s_of(p):
            l, u = cate_bounds(p[1][0], p[1][1], p[0][0], p[0][1], G)
            return l if variant.startswith("rank_l") else score_sb(l, u, b)
        rule = calibrate_threshold(s_of(pc), kc, b, eps, pos_only=not variant.endswith("topb"))
        pi_ev = apply_rule(rule, s_of(pe), ke)
        pi_big = apply_rule(rule, s_of(pb), kb)
        psi[:, j] = worst_case_value_score(pi_ev, b, Dev["T"], Dev["R"], Dev["Y"],
                                           Dev["e1"], a1, c1, a0, c0, G)
        tl, tu = cate_bounds(ta1, tc1, ta0, tc0, G)
        pf = pi_big.astype(float)
        out["rule"].append(rule["kind"])
        out["mass"].append(float(pf.mean()))
        out["A_true"].append(float(np.mean((pf - b) * tau)))
        out["Am_true"].append(float(np.mean((pf - b) * np.where(pi_big, tl, tu))))

    theta, se, lcb, crit, valid = simultaneous_lcb(psi, alpha_ev, B, rng)

    # naive baseline: complete-case / MAR uplift q1 - q0, exact top-b on population
    q1 = pb[1][0] / (1 - pb[1][1])
    q0 = pb[0][0] / (1 - pb[0][1])
    naive = q1 - q0
    naive_A = {}
    for b in b_grid:
        thr = np.quantile(naive, 1 - b)
        pf = (naive > thr).astype(float)
        naive_A[str(b)] = float(np.mean((pf - b) * tau))

    return dict(coords=[[b, (None if np.isinf(G) else G)] for b, G in coords],
                theta=theta.tolist(), se=np.where(np.isfinite(se), se, -1).tolist(),
                lcb=np.where(np.isfinite(lcb), lcb, -1e9).tolist(),
                crit=float(crit), valid=valid.tolist(), eps=float(eps),
                naive_A=naive_A, **out)
