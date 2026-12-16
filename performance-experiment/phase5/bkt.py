from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import minimize

try:                       # Numba compiles the likelihood loop (same math, ~50-100x faster)
    from numba import njit
except ImportError:        # falls back to plain Python if numba is not installed
    def njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]

EPS = 1e-6

# Parameter order: p(L0), p(learn), p(guess), p(slip)
DEFAULT_X0 = np.array([0.2, 0.1, 0.2, 0.1])
BOUNDS = {
    # Original setting used for the main results.
    "wide": [(0.001, 0.999)] * 4,
    # Common BKT convention that rules out degenerate fits (sensitivity check).
    "tight": [(0.001, 0.999), (0.001, 0.999), (0.001, 0.3), (0.001, 0.1)],
}


def _clip_params(x):
    return np.clip(x, 0.001, 0.999)


def pack(sequences):
    """Flatten a list of (y, scored[, ...]) sequences into contiguous arrays for Numba.
    Returns (y int64, scored bool, offsets int64) with sequence i = y[off[i]:off[i+1]]."""
    ys = [np.asarray(s[-2], dtype=np.int64) for s in sequences]
    ms = [np.asarray(s[-1], dtype=np.bool_) for s in sequences]
    off = np.zeros(len(ys) + 1, dtype=np.int64)
    off[1:] = np.cumsum([len(y) for y in ys])
    return np.concatenate(ys), np.concatenate(ms), off


@njit(cache=True)
def _nll_core(priors, cls, learn, guess, slip, y, scored, off):
    """BKT negative log-likelihood. priors[cls[i]] is sequence i's initial knowledge.
    Every observed response updates knowledge; only scored rows enter the likelihood."""
    total = 0.0
    for i in range(off.shape[0] - 1):
        mastery = priors[cls[i]]
        for t in range(off[i], off[i + 1]):
            obs = y[t]
            p_correct = mastery * (1 - slip) + (1 - mastery) * guess
            if scored[t]:
                prob = p_correct if obs == 1 else 1 - p_correct
                total -= np.log(max(prob, EPS))
            if obs == 1:
                mastery = mastery * (1 - slip) / max(p_correct, EPS)
            else:
                mastery = mastery * slip / max(1 - p_correct, EPS)
            # Rounding can push knowledge slightly past 1 on very long sequences,
            # which then compounds; keep it a valid probability.
            mastery = min(max(mastery, 0.0), 1.0)
            mastery = mastery + (1 - mastery) * learn
    return total


def _skill_nll_packed(params, y, scored, off, zeros):
    p0, learn, guess, slip = _clip_params(params)
    return _nll_core(np.array([p0]), zeros, learn, guess, slip, y, scored, off)


def _skill_nll(params, sequences):
    """Original interface (list of (y, scored) sequences); kept for tests and reuse."""
    y, m, off = pack(sequences)
    return _skill_nll_packed(params, y, m, off, np.zeros(len(off) - 1, dtype=np.int64))


def random_start(rng, bounds, n_priors=1):
    """A random but plausible starting point inside the bounds.
    Layout: n_priors initial-knowledge values, then learn, guess, slip."""
    priors = np.sort(rng.uniform(0.05, 0.9, n_priors))
    rest = np.array([rng.uniform(0.01, 0.4), rng.uniform(0.05, 0.35), rng.uniform(0.05, 0.35)])
    x = np.concatenate([priors, rest])
    lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
    return np.clip(x, lo, np.minimum(hi, 0.999) - 1e-3)


def multi_start(fun, x0, args, bounds, n_restarts, rng, n_priors=1):
    """Fit from the default start plus n_restarts random starts; keep the best.
    Start 0 is always the original default, so the result is never worse than
    the single-start fit. Returns (best_x, diagnostics)."""
    lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
    starts = [np.clip(x0, lo, hi)] + [random_start(rng, bounds, n_priors) for _ in range(n_restarts)]
    fits = [minimize(fun, x0=s, args=args, method="L-BFGS-B", bounds=bounds) for s in starts]
    nll = np.array([f.fun for f in fits])
    best = int(np.argmin(nll))
    diag = {"nll_default": float(nll[0]), "nll_best": float(nll[best]), "best_start": best,
            "n_starts": len(starts), "converged": bool(fits[best].success)}
    return _clip_params(fits[best].x), diag


def fit_bkt(train_groups, skill_col, n_restarts=0, bounds="wide", seed=0):
    by_skill = {}
    for _, g in train_groups:
        for skill, sg in g.groupby(skill_col, sort=False):
            by_skill.setdefault(str(skill), []).append((sg.correct.astype(int).to_numpy(),
                                                         sg.is_scored.astype(bool).to_numpy()))
    rng = np.random.default_rng(seed)
    params, diag = {}, {}
    for skill, seqs in by_skill.items():
        if not any(mask.any() for _, mask in seqs):
            continue
        y, m, off = pack(seqs)
        args = (y, m, off, np.zeros(len(off) - 1, dtype=np.int64))
        params[skill], d = multi_start(_skill_nll_packed, DEFAULT_X0, args, BOUNDS[bounds], n_restarts, rng)
        d["n_scored"] = int(sum(m.sum() for _, m in seqs))
        diag[skill] = d
    # Pooled fallback for unseen or unfit skills.
    pooled = np.mean(np.vstack(list(params.values())), axis=0) if params else DEFAULT_X0
    return {"params": params, "pooled": pooled, "diag": diag}


def bkt_params_frame(model, prior_names=("p0",)):
    """One row per skill: fitted parameters plus fit diagnostics."""
    cols = list(prior_names) + ["learn", "guess", "slip"]
    rows = []
    for skill, x in model["params"].items():
        row = {"skill": skill, **dict(zip(cols, map(float, x)))}
        row.update(model.get("diag", {}).get(skill, {}))
        rows.append(row)
    return pd.DataFrame(rows)


def predict_bkt(model, groups, skill_col):
    rows = []
    for sid, g in groups:
        mastery = {}
        for r in g.itertuples(index=False):
            d = r._asdict(); skill = str(d[skill_col])
            p0, learn, guess, slip = model["params"].get(skill, model["pooled"])
            L = mastery.get(skill, p0)
            p = L * (1 - slip) + (1 - L) * guess
            rows.append((sid, int(d["position"]), int(d["correct"]), bool(d["is_scored"]), float(p)))
            obs = int(d["correct"])
            if obs == 1:
                L = L * (1 - slip) / max(p, EPS)
            else:
                L = L * slip / max(1 - p, EPS)
            L = min(max(L, 0.0), 1.0)      # guard against rounding drift (see _nll_core)
            mastery[skill] = L + (1 - L) * learn
    return rows