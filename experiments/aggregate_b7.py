"""Summarize the Oregon runs: cert rate, holdout value of certified policies, budget mass."""
import json, sys, numpy as np, collections
f = sys.argv[1] if len(sys.argv) > 1 else "results/B7/runs.jsonl"
R = [json.loads(l) for l in open(f)]
R = [r for r in R if r["status"] == "ok"]
by = collections.defaultdict(list)
for r in R: by[r["outcome"]].append(r)
for o, rs in by.items():
    coords = rs[0]["coords"]
    lcb = np.array([r["lcb"] for r in rs]); hA = np.array([r["hold_A"] for r in rs]); m = np.array([r["mass"] for r in rs])
    print(f"== {o}  n_seeds={len(rs)}")
    print(" b    G     cert   holdA|cert  min holdA|cert  maxmass-b  naive_hold")
    for j, (b, G) in enumerate(coords):
        c = lcb[:, j] > 0
        ha = hA[c, j].mean() if c.any() else float('nan'); mn = hA[c, j].min() if c.any() else float('nan')
        nv = np.mean([r["naive"][str(b)][0] for r in rs])
        if G in (1.0, 1.05, 1.1, 1.25, None):
            print(f" {b:.1f} {str(G):5s} {c.mean():.3f}  {ha:+.4f}   {mn:+.4f}   {(m[:,j]-b).max():+.4f}   {nv:+.4f}")
