from __future__ import annotations
import numpy as np
from scipy.optimize import minimize

EPS = 1e-6


def _clip_params(x):
    # p(L0), p(learn), p(guess), p(slip)
    return np.clip(x, 0.001, 0.999)


def _skill_nll(params, sequences):
    p0, learn, guess, slip = _clip_params(params)
    total = 0.0
    for y, scored in sequences:
        mastery = p0
        for obs, use in zip(y, scored):
            p_correct = mastery * (1 - slip) + (1 - mastery) * guess
            if use:
                prob = p_correct if obs == 1 else 1 - p_correct
                total -= np.log(max(prob, EPS))
            # Every observed response updates knowledge, even if the row is
            # context-only and not part of the supervised/scored objective.
            if obs == 1:
                denom = max(p_correct, EPS)
                mastery = mastery * (1 - slip) / denom
            else:
                denom = max(1 - p_correct, EPS)
                mastery = mastery * slip / denom
            mastery = mastery + (1 - mastery) * learn
    return total


def fit_bkt(train_groups, skill_col):
    by_skill = {}
    for _, g in train_groups:
        for skill, sg in g.groupby(skill_col, sort=False):
            by_skill.setdefault(str(skill), []).append((sg.correct.astype(int).to_numpy(),
                                                         sg.is_scored.astype(bool).to_numpy()))
    params = {}
    for skill, seqs in by_skill.items():
        if not any(mask.any() for _, mask in seqs):
            continue
        res = minimize(_skill_nll, x0=np.array([0.2, 0.1, 0.2, 0.1]), args=(seqs,),
                       method="L-BFGS-B", bounds=[(0.001, .999)] * 4)
        params[skill] = _clip_params(res.x)
    # Pooled fallback for unseen or unfit skills.
    pooled = np.mean(np.vstack(list(params.values())), axis=0) if params else np.array([.2, .1, .2, .1])
    return {"params": params, "pooled": pooled}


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
            mastery[skill] = L + (1 - L) * learn
    return rows
