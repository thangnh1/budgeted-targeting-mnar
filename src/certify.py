"""Simultaneous LCB via Gaussian multiplier max-t bootstrap."""
import numpy as np


def simultaneous_lcb(psi, alpha, B=1000, rng=None, min_sd=1e-10):
    """psi: (n, M) per-unit scores. Returns theta, se, lcb, crit, valid mask."""
    rng = np.random.default_rng(rng)
    n, M = psi.shape
    theta = psi.mean(0)
    sd = psi.std(0, ddof=1)
    valid = sd > min_sd
    se = np.where(valid, sd / np.sqrt(n), np.inf)
    lcb = np.full(M, -np.inf)
    if not valid.any():
        return theta, se, lcb, np.nan, valid
    cen = (psi[:, valid] - theta[valid]) / sd[valid]
    xi = rng.standard_normal((B, n))
    tstat = (xi @ cen) / np.sqrt(n)            # (B, Mv), one-sided upper
    crit = np.quantile(tstat.max(1), 1 - alpha)
    lcb[valid] = theta[valid] - crit * se[valid]
    return theta, se, lcb, crit, valid
