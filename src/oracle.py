"""Population quantities for a known design (Theorem 1)."""
import numpy as np
from .bounds import cate_bounds, score_sb


def oracle_V(dgp, X, b, G):
    """V_b(G) = int_{1-b}^1 [Q_s]_+ - b E[u], empirical over X."""
    a1, c1 = dgp.nuisances(X, 1)
    a0, c0 = dgp.nuisances(X, 0)
    l, u = cate_bounds(a1, c1, a0, c0, G)
    s = score_sb(l, u, b)
    n = len(s)
    k = int(np.floor(b * n))
    top = np.sort(s)[::-1][:k]
    return float(np.clip(top, 0, None).sum() / n - b * u.mean())


def oracle_gamma_star(dgp, X, b, grid=None):
    """Largest grid Gamma with V_b(Gamma) > 0 (1.0 if none; inf if V(inf)>0)."""
    if oracle_V(dgp, X, b, np.inf) > 0:
        return np.inf
    grid = grid if grid is not None else np.exp(np.linspace(0, np.log(20), 400))
    vals = np.array([oracle_V(dgp, X, b, g) for g in grid])
    pos = np.where(vals > 0)[0]
    return float(grid[pos.max()]) if len(pos) else 1.0
