"""Power summary of B1_full at b = .3 with the assumed Gamma equal to Gamma0 (Table 1).

    python experiments/power_table_b1.py
"""
import glob, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = 0.3
recs = {}
for f in glob.glob(f"{ROOT}/results/B1_full/part-*.jsonl"):
    for l in open(f):
        try: d = json.loads(l)
        except Exception: continue
        if d.get("status") == "ok": recs.setdefault(d["cell"], []).append(d)
oc = json.load(open(f"{ROOT}/results/oracle_gstar.json"))
import yaml
cfg = {c["id"]: c for c in yaml.safe_load(open(f"{ROOT}/experiments/configs/B1_full.yaml"))["cells"]}
out = {}
for cid, rs in sorted(recs.items()):
    fam, g, n = cid.split("_"); G0 = float(g[1:])
    coords = [(b, np.inf if G is None else G) for b, G in rs[0]["coords"]]
    key = json.dumps(cfg[cid]["dgp"], sort_keys=True); gstar = float(oc[key][str(B)])
    js = [i for i, (b, G) in enumerate(coords) if b == B]; Gs = np.array([coords[i][1] for i in js])
    j0 = [i for i in js if coords[i][1] == G0][0]
    lcb = np.array([r["lcb"] for r in rs]); At = np.array([r["A_true"] for r in rs])
    cert0 = lcb[:, j0] > 0
    glow = np.array([max([1.0] + [G for i, G in zip(js, Gs) if lcb[k, i] > 0]) for k in range(len(rs))])
    Vor = float(oc[key]["V"][f"{B}|{G0}"])
    out[cid] = dict(fam=fam, G0=G0, n=n, reps=len(rs), cert=float(cert0.mean()), glow_med=float(np.median(glow)),
                    glow_ge=float(np.mean(glow > 1)), gstar=gstar, deployed=float(np.mean(np.where(cert0, At[:, j0], 0.0))), V=Vor)
json.dump(out, open(f"{ROOT}/results/power_table_b1.json", "w"), indent=1)
for cid, o in out.items():
    print(f"{cid:18s} cert@G0={o['cert']:.3f}  Glow med={o['glow_med']:<5} P(Glow>1)={o['glow_ge']:.2f}  G*={o['gstar']:.2f}  deployed={o['deployed']:+.4f}  V={o['V']:+.4f}")
