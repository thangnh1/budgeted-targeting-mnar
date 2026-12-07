"""Budget calibration on the calibration split: DKW slack, largest feasible
prefix of the ranking, and tie-breaking keys."""
import numpy as np


def tie_key(X):
    """Deterministic pseudo-uniform secondary key from covariates."""
    v = np.linspace(1.3, 7.7, X.shape[1])
    z = np.sin(np.asarray(X, float) @ v * 12.9898 + 0.233) * 43758.5453
    return z - np.floor(z)


def dkw_eps(n_cal, M, delta):
    return np.sqrt(np.log(2.0 * M / delta) / (2.0 * n_cal))


def calibrate_threshold(s_cal, key_cal, b, eps, pos_only=True):
    """Return rule dict: {'empty'}|{'all_pos'}|{'thr': (s_k, key_k)}."""
    n = len(s_cal)
    if b <= eps:
        return {"kind": "empty"}
    kmax = int(np.floor((b - eps) * n))
    pos = s_cal > 0 if pos_only else np.ones(n, bool)
    if pos.sum() <= kmax:
        return {"kind": "all_pos"}
    if kmax <= 0:
        return {"kind": "empty"}
    order = np.lexsort((-key_cal, -s_cal))  # desc by s, then key
    k = order[kmax - 1]
    return {"kind": "thr", "s": float(s_cal[k]), "key": float(key_cal[k]), "pos_only": pos_only}


def apply_rule(rule, s, key):
    if rule["kind"] == "empty":
        return np.zeros(len(s), dtype=bool)
    if rule["kind"] == "all_pos":
        return s > 0
    ts, tk = rule["s"], rule["key"]
    above = (s > ts) | ((s == ts) & (key >= tk))
    return (s > 0) & above if rule.get("pos_only", True) else above
