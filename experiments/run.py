"""Resumable task runner for the simulation blocks.

    python experiments/run.py --block B1_full --workers 8

Each task = (cell, rep); results appended (fsync) to results/<block>/part-<pid>.jsonl.
Re-running skips tasks already recorded (ok or error, unless --retry-errors).
Order is rep-major so stopping early leaves every cell with equal reps."""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")   # one thread per worker (avoid oversubscription)
import argparse, glob, hashlib, json, shutil, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import yaml

MIN_FREE_GB = 5.0


def code_hash():
    h = hashlib.sha256()
    for f in sorted(glob.glob(os.path.join(ROOT, "src", "*.py"))):
        h.update(open(f, "rb").read())
    return h.hexdigest()[:12]


def seed_of(tid):
    return int(hashlib.sha256(tid.encode()).hexdigest(), 16) % (2 ** 31)


def build_tasks(cfg):
    cells = cfg["cells"]
    R = max(c.get("reps", cfg["reps"]) for c in cells)
    out = []
    for r in range(R):
        for c in cells:
            if r < c.get("reps", cfg["reps"]):
                out.append((f"{c['id']}-r{r:04d}", c, r))
    return out


def read_done(resdir, retry_errors):
    done, err = set(), 0
    for f in glob.glob(os.path.join(resdir, "part-*.jsonl")):
        for line in open(f):
            try:
                d = json.loads(line)
            except Exception:
                continue                      # torn last line after a crash
            if d.get("status") == "ok" or not retry_errors:
                done.add(d["task"])
            err += d.get("status") != "ok"
    return done, err


_G = {}


def _init(resdir, cfg, chash):
    import numpy as np
    from src.dgp import TrackingDGP
    rng = np.random.default_rng(12345)
    _G["Xbig"] = TrackingDGP().X(cfg["xbig"], rng)
    _G["cfg"], _G["hash"] = cfg, chash
    _G["fh"] = open(os.path.join(resdir, f"part-{os.getpid()}.jsonl"), "a")


def _work(task):
    from src.pipeline import run_rep
    tid, cell, r = task
    cfg = _G["cfg"]
    t0 = time.time()
    rec = dict(task=tid, cell=cell["id"], rep=r, code=_G["hash"])
    try:
        res = run_rep(cell, seed_of(f"{cell.get('pair', cell['id'])}-r{r:04d}"), _G["Xbig"], alpha=cfg["alpha"], delta=cfg["delta"],
                      K=cfg["K"], B=cfg["B"], variant=cell.get("variant", "full"))
        rec.update(status="ok", **res)
    except Exception:
        rec.update(status="error", tb=traceback.format_exc()[-2000:])
    rec["sec"] = round(time.time() - t0, 2)
    fh = _G["fh"]
    fh.write(json.dumps(rec) + "\n"); fh.flush(); os.fsync(fh.fileno())
    return rec["status"], rec["sec"]


def free_gb(path):
    return shutil.disk_usage(path).free / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--retry-errors", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(os.path.join(ROOT, "experiments/configs", a.block + ".yaml")))
    resdir = os.path.join(ROOT, "results", a.block)
    os.makedirs(resdir, exist_ok=True)
    tasks = build_tasks(cfg)
    done, nerr = read_done(resdir, a.retry_errors)
    todo = [t for t in tasks if t[0] not in done]
    if a.limit:
        todo = todo[:a.limit]
    total, chash = len(tasks), code_hash()
    print(f"[{time.ctime()}] {a.block}: total={total} done={len(done)} todo={len(todo)} code={chash}", flush=True)
    if not todo:
        return 0
    prog = os.path.join(resdir, "progress.json")
    t0, ndone, nok, nfail, secs, last = time.time(), 0, 0, 0, 0.0, 0
    it = iter(todo)
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(resdir, cfg, chash)) as ex:
        inflight = set()
        stop = None
        while True:
            while stop is None and len(inflight) < 3 * a.workers:
                t = next(it, None)
                if t is None:
                    break
                inflight.add(ex.submit(_work, t))
            if not inflight:
                break
            fin, inflight = wait(inflight, timeout=30, return_when=FIRST_COMPLETED)
            for f in fin:
                st, s = f.result()
                ndone += 1; secs += s
                nok += st == "ok"; nfail += st != "ok"
            now = time.time()
            if now - last > 30 or not inflight:
                last = now
                rate = ndone / max(now - t0, 1e-9)
                remaining = len(todo) - ndone
                info = dict(block=a.block, total=total, done=len(done) + ndone, todo_left=remaining,
                            ok_this_run=nok, err_this_run=nfail, prev_err=nerr, tasks_per_s=round(rate, 3),
                            eta_h=round(remaining / max(rate, 1e-9) / 3600, 2),
                            free_gb=round(free_gb(ROOT), 1), code=chash,
                            updated=time.ctime(), stop_reason=stop)
                json.dump(info, open(prog + ".tmp", "w")); os.replace(prog + ".tmp", prog)
                if free_gb(ROOT) < MIN_FREE_GB and stop is None:
                    stop = "low_disk"; print("STOP: low disk", flush=True)
    print(f"[{time.ctime()}] finished run: ok={nok} err={nfail} stop={stop}", flush=True)
    return 3 if stop else 0


if __name__ == "__main__":
    sys.exit(main())
