"""Oregon benchmark (Section 7), resumable.

    python experiments/run_oregon.py --seeds 200              # full grid -> results/B7
    python experiments/run_oregon.py --seeds 200 --b 0.3 --B 10000 --out B7_single_b
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, json, sys, time, traceback
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from src.oregon import run_oregon
ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=30); ap.add_argument("--n-jobs", type=int, default=4); ap.add_argument("--b", type=float, default=None); ap.add_argument("--out", default="B7"); ap.add_argument("--B", type=int, default=10000); ap.add_argument("--strat", choices=["draw"], default=None)
a = ap.parse_args(); out = os.path.join(ROOT, "results", a.out); os.makedirs(out, exist_ok=True)
fp = os.path.join(out, "runs.jsonl"); done = set()
if os.path.exists(fp):
    for l in open(fp):
        try: done.add(json.loads(l)["task"])
        except Exception: pass
tasks = [(oc, s) for s in range(a.seeds) for oc in ["ohp", "ed", "snap"]]
print(f"[{time.ctime()}] B7 total={len(tasks)} done={len(done)}", flush=True)
for oc, s in tasks:
    tid = f"{oc}_s{s}"
    if tid in done: continue
    t = time.time(); rec = dict(task=tid, outcome=oc, seed=s)
    try: rec.update(status="ok", **run_oregon(ROOT, oc, seed=7000 + s, n_jobs=a.n_jobs, b_grid=([a.b] if a.b else None), B=a.B, strat=a.strat))
    except Exception: rec.update(status="error", tb=traceback.format_exc()[-2000:])
    rec["sec"] = round(time.time() - t, 1)
    with open(fp, "a") as f: f.write(json.dumps(rec) + "\n"); f.flush(); os.fsync(f.fileno())
    print(f"[{time.ctime()}] {tid} {rec['status']} {rec['sec']}s", flush=True)
print("DONE B7", flush=True)
