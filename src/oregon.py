"""Oregon Health Insurance Experiment benchmark.

T is the lottery draw (restricted to single-person households, so the assignment
probability is constant), R is the 12-month survey return indicator, and Y is a
complete administrative outcome. The analysis sample only sees Y where R = 1;
a holdout keeps the complete Y and is used to evaluate the selected rules.
"""
import numpy as np
import pandas as pd

G_GRID = [1.0, 1.05, 1.1, 1.25, 1.5, 2.0, np.inf]
B_GRID = [0.1, 0.2, 0.3, 0.5]

FEATS = ["birthyear_list", "female_list", "english_list", "self_list", "first_day_list", "last_day_list",
         "have_phone_list", "pobox_list", "zip_msa_list", "week_list"]  # pre-lottery list variables only
OUTCOMES = {"ohp": ("stateprograms", "ohp_all_ever_firstn_30sep2009"),
            "ed": ("ed", "any_visit_ed"),
            "snap": ("stateprograms", "snap_ever_firstn_survey12m")}


def ipw_adv(pi, b, T, Y, e1):
    """IPW estimate (and s.e.) of A(pi; b) = E[(pi - b) tau] with complete outcomes."""
    v = (pi.astype(float) - b) * (T * Y / e1 - (1 - T) * Y / (1 - e1))
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))


def design(X):
    """One-hot week, standardized birth year, binary indicators; drops constant columns."""
    cols, names = [], []
    for j, f in enumerate(FEATS):
        v = X[:, j]; u = np.unique(v)
        if len(u) <= 1:
            continue
        if f == "week_list":
            for w in u[1:]:
                cols.append((v == w).astype(float)); names.append(f"week={int(w)}")
        elif f == "birthyear_list":
            cols.append((v - v.mean()) / v.std()); names.append("birthyear_std")
        else:
            cols.append((v == u[1]).astype(float)); names.append(f)
    return np.column_stack(cols), names


def load(root, outcome="ohp", strat=None):
    D = f"{root}/data/raw/oregon_dl/OHIE_Public_Use_Files/OHIE_Data/"
    rd = lambda f: pd.read_stata(D + f"oregonhie_{f}_vars.dta", convert_categoricals=False)
    df = rd("descriptive").merge(rd("survey12m"), on="person_id")
    df = df[(df.sample_12m == 1) & (df.numhh_list == 1)]
    src, y = OUTCOMES[outcome]
    df = df.merge(rd(src)[["person_id", y]], on="person_id").dropna(subset=[y])
    X = df[FEATS].apply(pd.to_numeric, errors="coerce").astype(float).values
    T = df.treatment.astype(int).values; R = df.returned_12m.astype(int).values
    Yfull = df[y].astype(int).values
    e1 = np.full(len(df), T.mean())
    if strat == "draw":  # lottery draw as a covariate, assignment probability by draw
        X = np.column_stack([X, df.draw_lottery.astype(float).values])
        e1 = df.groupby("draw_lottery").treatment.transform("mean").astype(float).values
    return dict(X=X, T=T, R=R, Y=Yfull * R, Yfull=Yfull, e1=e1, hh=df.household_id.values)


def run_oregon(root, outcome, seed, alpha=0.1, delta=0.02, K=2, B=10000, n_jobs=4,
               b_grid=None, g_grid=None, strat=None):
    """One replication: a random 20% holdout keeps the complete outcome; the
    certification procedure runs on the remaining 80%, which sees Y only for
    survey respondents."""
    from .bounds import cate_bounds, score_sb, worst_case_value_score
    from .calibrate import dkw_eps, calibrate_threshold, apply_rule
    from .certify import simultaneous_lcb
    from .learners import Nuisance, crossfit_predict
    b_grid = b_grid or B_GRID; g_grid = g_grid or G_GRID
    d = load(root, outcome, strat); X, T, R, Yf = d["X"], d["T"], d["R"], d["Yfull"]; e = d["e1"]
    rng = np.random.default_rng(seed); n = len(T); perm = rng.permutation(n); nh = int(0.2 * n)
    ih, iw = perm[:nh], perm[nh:]
    Xw, Tw, Rw, Yw = X[iw], T[iw], R[iw], Yf[iw] * R[iw]
    nw = len(iw); n1, n2 = int(0.4 * nw), int(0.6 * nw)
    tr, cal, ev = np.arange(n1), np.arange(n1, n2), np.arange(n2, nw)
    params = dict(n_jobs=n_jobs, n_estimators=300, min_child_samples=200)
    nu = Nuisance(params, seed % 100000).fit(Xw[tr], Tw[tr], Rw[tr], Yw[tr])
    pc, pe, ph = nu.predict(Xw[cal]), nu.predict(Xw[ev]), nu.predict(X[ih])
    # covariates are discrete, so break ties with an independent uniform key
    xi = np.random.default_rng(seed + 99991).uniform(size=n)
    kc, ke, kh = xi[iw][cal], xi[iw][ev], xi[ih]
    a1, c1, a0, c0 = crossfit_predict(Xw[ev], Tw[ev], Rw[ev], Yw[ev], K, seed % 100000 + 7, params)
    coords = [(b, G) for b in b_grid for G in g_grid]
    eps = dkw_eps(len(cal), len(coords), delta)
    psi = np.empty((len(ev), len(coords))); hold = []
    e_ev = e[iw][ev]
    for j, (b, G) in enumerate(coords):
        s_of = lambda p: score_sb(*cate_bounds(p[1][0], p[1][1], p[0][0], p[0][1], G), b)
        rule = calibrate_threshold(s_of(pc), kc, b, eps)
        pi_ev = apply_rule(rule, s_of(pe), ke); pi_h = apply_rule(rule, s_of(ph), kh)
        psi[:, j] = worst_case_value_score(pi_ev, b, Tw[ev], Rw[ev], Yw[ev], e_ev, a1, c1, a0, c0, G)
        hold.append((rule["kind"], float(pi_h.mean()), *ipw_adv(pi_h, b, T[ih], Yf[ih], e[ih])))
    theta, se, lcb, crit, valid = simultaneous_lcb(psi, alpha - delta, B, rng)
    q1 = ph[1][0] / (1 - ph[1][1]); q0 = ph[0][0] / (1 - ph[0][1]); naive = {}
    for b in b_grid:
        pi = (q1 - q0) > np.quantile(q1 - q0, 1 - b); naive[str(b)] = ipw_adv(pi, b, T[ih], Yf[ih], e[ih])
    return dict(coords=[[b, None if np.isinf(G) else G] for b, G in coords], theta=theta.tolist(),
                lcb=np.where(np.isfinite(lcb), lcb, -1e9).tolist(), se=np.where(np.isfinite(se), se, -1).tolist(),
                crit=float(crit), eps=float(eps), resp_rate=float(Rw.mean()), rule=[h[0] for h in hold],
                mass=[h[1] for h in hold], hold_A=[h[2] for h in hold], hold_se=[h[3] for h in hold], naive=naive)
