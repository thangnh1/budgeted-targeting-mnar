"""Sharp odds-ratio bounds on the arm means and the CATE (Lemma 1).

Identified nuisances per arm t: c_t = P(R=0|x,t), a_t = P(R=1,Y=1|x,t),
q_t = a_t/(1-c_t).  Sensitivity: OR between P(Y=1|R=0) and q_t in [1/G, G].
G = np.inf is the unrestricted (Manski) endpoint: mu^- = a, mu^+ = a + c.
"""
import numpy as np


def L(q, G):
    if np.isinf(G):
        return np.zeros_like(q)
    return q / (q + G * (1.0 - q))


def U(q, G):
    if np.isinf(G):
        return np.ones_like(q)
    return G * q / (G * q + 1.0 - q)


def dL(q, G):
    if np.isinf(G):
        return np.zeros_like(q)
    return G / (q + G * (1.0 - q)) ** 2


def dU(q, G):
    if np.isinf(G):
        return np.zeros_like(q)
    return G / (G * q + 1.0 - q) ** 2


def mu_bounds(a, c, G):
    """Return (mu_minus, mu_plus) for one arm."""
    q = a / (1.0 - c)
    return a + c * L(q, G), a + c * U(q, G)


def cate_bounds(a1, c1, a0, c0, G):
    """l = mu1^- - mu0^+, u = mu1^+ - mu0^-."""
    m1l, m1u = mu_bounds(a1, c1, G)
    m0l, m0u = mu_bounds(a0, c0, G)
    return m1l - m0u, m1u - m0l


def score_sb(l, u, b):
    """s_b = (1-b) l + b u = l + b w."""
    return (1.0 - b) * l + b * u


def partials(a, c, G, upper):
    """d mu_h / d a and d mu_h / d c for h = U (upper) or L (lower)."""
    q = a / (1.0 - c)
    h, dh = (U(q, G), dU(q, G)) if upper else (L(q, G), dL(q, G))
    da = 1.0 + c / (1.0 - c) * dh
    dc = h + c * q / (1.0 - c) * dh
    return da, dc


def worst_case_value_score(pi, b, T, R, Y, e1, a1, c1, a0, c0, G):
    """Orthogonal score psi_i for A^-(pi; G, b) = E[(pi - b) tau_w].

    tau_w = l where pi=1 (mu1 lower, mu0 upper), u where pi=0.
    Returns per-unit psi (its mean estimates A^-).
    """
    pi = pi.astype(float)
    RY = R * Y
    out = np.zeros_like(a1)
    # arm-1 bound uses lower where pi=1, upper where pi=0; arm-0 the reverse
    m1l, m1u = mu_bounds(a1, c1, G)
    m0l, m0u = mu_bounds(a0, c0, G)
    tau_w = np.where(pi == 1, m1l - m0u, m1u - m0l)
    da1_l, dc1_l = partials(a1, c1, G, upper=False)
    da1_u, dc1_u = partials(a1, c1, G, upper=True)
    da0_l, dc0_l = partials(a0, c0, G, upper=False)
    da0_u, dc0_u = partials(a0, c0, G, upper=True)
    da1 = np.where(pi == 1, da1_l, da1_u)
    dc1 = np.where(pi == 1, dc1_l, dc1_u)
    da0 = np.where(pi == 1, da0_u, da0_l)
    dc0 = np.where(pi == 1, dc0_u, dc0_l)
    corr1 = (T == 1) / e1 * (da1 * (RY - a1) + dc1 * ((1 - R) - c1))
    corr0 = (T == 0) / (1.0 - e1) * (da0 * (RY - a0) + dc0 * ((1 - R) - c0))
    out = (pi - b) * (tau_w + corr1 - corr0)
    return out
