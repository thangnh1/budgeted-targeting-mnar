"""Safety metrics per cell for a simulation block.

    python experiments/aggregate_b1.py B1_full
"""
import glob, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import yaml
from src.dgp import TrackingDGP
from src.oracle import oracle_V

ALPHA, DELTA = 0.10, 0.02


def gamma_star(dgp, X, b, hi=50.0):
    if oracle_V(dgp, X, b, np.inf) > 0:
        return np.inf
    if oracle_V(dgp, X, b, 1.0) <= 0:
        return 1.0
    lo = 1.0
    if oracle_V(dgp, X, b, hi) > 0:
        return hi
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if oracle_V(dgp, X, b, mid) > 0 else (lo, mid)
    return lo


def main(block):
    cfg = yaml.safe_load(open(os.path.join(ROOT, "experiments/configs", block + ".yaml")))
    cells = {c["id"]: c for c in cfg["cells"]}
    recs = {}
    for f in glob.glob(os.path.join(ROOT, "results", block, "part-*.jsonl")):
        for line in open(f):
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("status") == "ok":
                recs.setdefault(d["cell"], []).append(d)
    ocache_p = os.path.join(ROOT, "results", "oracle_gstar.json")
    ocache = json.load(open(ocache_p)) if os.path.exists(ocache_p) else {}
    Xo = TrackingDGP().X(400000, np.random.default_rng(999))
    rows = []
    for cid, rs in sorted(recs.items()):
        c = cells[cid]; G0 = c["dgp"]["G0"]
        coords = [(b, np.inf if G is None else G) for b, G in rs[0]["coords"]]
        bs = sorted(set(b for b, _ in coords))
        key = json.dumps(c["dgp"], sort_keys=True)
        if key not in ocache:
            dgp = TrackingDGP(**c["dgp"])
            ocache[key] = {str(b): gamma_star(dgp, Xo, b) for b in bs}
            ocache[key]["V"] = {f"{b}|{G}": oracle_V(dgp, Xo, b, G) for b, G in coords}
            json.dump(ocache, open(ocache_p, "w"), default=str)
        gs = {b: float(ocache[key][str(b)]) for b in bs}
        lcb = np.array([r["lcb"] for r in rs]); th = np.array([r["theta"] for r in rs])
        se = np.array([r["se"] for r in rs]); Am = np.array([r["Am_true"] for r in rs])
        At = np.array([r["A_true"] for r in rs]); mass = np.array([r["mass"] for r in rs])
        cert = lcb > 0
        B = np.array([b for b, _ in coords]); Gs = np.array([G for _, G in coords])
        ok_G = Gs >= G0 - 1e-9
        harm = cert & (At < 0)
        glow_bad = np.zeros(len(rs), bool)
        for b in bs:
            jj = np.where(B == b)[0]
            for i in range(len(rs)):
                cg = [Gs[j] for j in jj if cert[i, j]]
                if cg and max(cg) > gs[b] + 1e-9:
                    glow_bad[i] = True
        naive_h = {b: float(np.mean([r["naive_A"][str(b)] < 0 for r in rs])) for b in bs}
        jG1 = [j for j in range(len(coords)) if Gs[j] == 1.0]
        rows.append(dict(
            cell=cid, reps=len(rs), G0=G0,
            sim_cov_miss=float(np.mean(np.any(lcb > Am, 1))),
            budget_viol=float(np.mean(np.any(mass > B + 1e-12, 1))),
            harm_any_Gge=float(np.mean(np.any(harm[:, ok_G], 1))),
            harm_any_Glt=float(np.mean(np.any(harm[:, ~ok_G], 1))) if (~ok_G).any() else None,
            harm_mar_cert=float(np.mean(np.any(harm[:, jG1], 1))),
            glow_exceeds_gstar=float(np.mean(glow_bad)),
            naive_harm=naive_h,
            gamma_star=gs,
            cert_rate={f"{b}|{'inf' if np.isinf(G) else G}": float(cert[:, j].mean()) for j, (b, G) in enumerate(coords)},
            bias_z_median=float(np.median(((th - Am) / np.where(se > 0, se, np.nan)).ravel())),
            sec_mean=float(np.mean([r["sec"] for r in rs])),
        ))
    out = os.path.join(ROOT, "results", block, "summary.json")
    json.dump(rows, open(out, "w"), indent=1, default=str)
    for r in rows:
        print(f"\n== {r['cell']}  reps={r['reps']}  G0={r['G0']}  Γ*={ {b: round(v,2) for b,v in r['gamma_star'].items()} }")
        print(f"  sim-coverage miss={r['sim_cov_miss']:.3f} (≤{ALPHA-DELTA})  budget viol={r['budget_viol']:.3f} (≤{DELTA})  "
              f"harm[Γ≥G0]={r['harm_any_Gge']:.3f} (≤{ALPHA})  harm[Γ<G0]={r['harm_any_Glt']}  harm@MAR-cert={r['harm_mar_cert']:.3f}")
        print(f"  Γlow>Γ*={r['glow_exceeds_gstar']:.3f}  naive harm={r['naive_harm']}  bias z median={r['bias_z_median']:.2f}  sec/rep={r['sec_mean']:.1f}")
        cr = r["cert_rate"]
        for b in sorted(set(k.split('|')[0] for k in cr)):
            print(f"  cert b={b}: " + " ".join(f"Γ{k.split('|')[1]}={v:.2f}" for k, v in cr.items() if k.split('|')[0] == b))


if __name__ == "__main__":
    main(sys.argv[1])
