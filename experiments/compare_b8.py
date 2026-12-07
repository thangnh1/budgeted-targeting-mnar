"""Coverage audit: simultaneous miss rates with targets on 1e5 (B8_coverage) and 1e6 (B8_truth) points, paired by replication."""
import glob, json, numpy as np, collections
def load(block):
    R = {}
    for f in glob.glob(f"results/{block}/part-*.jsonl"):
        for l in open(f):
            try: d = json.loads(l)
            except Exception: continue
            if d.get("status") == "ok": R[(d["cell"], d["rep"])] = d
    return R
A, B = load("B8_coverage"), load("B8_truth")
by = collections.defaultdict(list)
for k, d in B.items():
    if k in A: by[k[0]].append((A[k], d))
miss = lambda d: np.any(np.array(d["lcb"]) > np.array(d["Am_true"]))
for c in sorted(by):
    p = by[c]; ma = np.array([miss(a) for a, _ in p]); mb = np.array([miss(b) for _, b in p])
    lcbdiff = max(np.abs(np.array(a["lcb"]) - np.array(b["lcb"])).max() for a, b in p)
    print(f"{c:28s} n={len(p):4d} miss@1e5={ma.mean():.3f} miss@1e6={mb.mean():.3f} (se {np.sqrt(mb.mean()*(1-mb.mean())/len(p)):.3f}) flips={int((ma!=mb).sum())} max|Δlcb|={lcbdiff:.1e}")
