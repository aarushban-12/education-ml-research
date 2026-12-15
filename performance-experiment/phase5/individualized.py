"""Individualized versions of PFA and BKT (the individualization experiment).

Each is a one-change copy of the standard model: it adds a student-level ability
term and keeps everything else identical (same skills, same training rows, same
fitting). If the ability-dependent calibration bias in PFA/BKT comes from the
lack of a student parameter, these versions should show much smaller bias.

Student ability (never IRT theta, never groups):
    a_i = smoothed proportion correct on the student's OWN early-window rows,
          shrunk toward the training-population mean with ALPHA pseudo-responses
          (empirical Bayes), then logit-transformed.
It uses only early-window responses, which precede every scored row, so no
evaluation response is used to predict itself. DKT/SAKT see the same early rows
as context, so the comparison is fair.

PFA-IND : standard per-skill PFA + one shared coefficient on a_i
          (the "student proficiency" term of AFM / Rasch-style models).
BKT-IND : BKT with a per-student prior (Pardos & Heffernan, 2010): students are
          split into 3 prior classes by a_i (tercile cut points from TRAINING
          students), and each skill learns a separate P(L0) per class. Learn,
          guess and slip stay per skill, as in standard BKT.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

from . import pfa as PFA
from .bkt import EPS, _clip_params

ALPHA = 10.0          # pseudo-responses for shrinkage
N_CLASSES = 3         # BKT prior classes (low / middle / high early accuracy)


# ---------------------------------------------------------------------------
# Student ability from the early window only
# ---------------------------------------------------------------------------
def early_ability(df, train_ids):
    """Return (dict user_id -> a_i on the logit scale, population mean)."""
    early = df.loc[df["in_early_window"].astype(bool), ["user_id", "correct"]]
    g = early.groupby("user_id")["correct"].agg(["sum", "count"])
    tr = g[g.index.isin(train_ids)]
    mu = float(tr["sum"].sum() / tr["count"].sum())          # training students only
    p = (g["sum"] + ALPHA * mu) / (g["count"] + ALPHA)
    p = p.clip(0.01, 0.99)
    a = np.log(p / (1 - p))
    # Students with no early rows (should not happen after Phase 4) get the mean.
    return a.to_dict(), float(np.log(mu / (1 - mu)))


# ---------------------------------------------------------------------------
# PFA-IND
# ---------------------------------------------------------------------------
class PFAIndModel:
    def __init__(self, base, ability, a_default, a_mean, a_sd):
        self.base, self.ability, self.a_default = base, ability, a_default
        self.a_mean, self.a_sd = a_mean, a_sd


def _a_column(df, model):
    a = df["user_id"].map(model.ability).fillna(model.a_default).to_numpy(float)
    return sp.csr_matrix(((a - model.a_mean) / model.a_sd).reshape(-1, 1))


def fit_pfa_ind(train_df, skill_col, ability, a_default):
    train = train_df.loc[train_df.is_scored].copy()
    if train.empty:
        raise ValueError("No scored training rows for PFA-IND")
    skills = sorted(train[skill_col].astype(str).unique())
    idx = {s: i for i, s in enumerate(skills)}
    sc_s = float(train["prior_correct_skill"].std()) or 1.0
    sc_f = float(train["prior_incorrect_skill"].std()) or 1.0
    a_tr = train["user_id"].map(ability).fillna(a_default).to_numpy(float)
    model = PFAIndModel(PFA.PFAModel(idx, sc_s, sc_f, None), ability, a_default,
                        float(a_tr.mean()), float(a_tr.std()) or 1.0)
    X = sp.hstack([PFA._design(train, skill_col, idx, sc_s, sc_f), _a_column(train, model)], format="csr")
    lr = LogisticRegression(C=PFA.C_REG, max_iter=PFA.MAX_ITER, solver="lbfgs")
    lr.fit(X, train["correct"].astype(int).to_numpy())
    if lr.n_iter_[0] >= PFA.MAX_ITER:
        print(f"  WARNING: PFA-IND did not converge in {PFA.MAX_ITER} iterations")
    model.base.lr = lr
    return model


def predict_pfa_ind(model, df, skill_col):
    b = model.base
    X = sp.hstack([PFA._design(df, skill_col, b.skill_index, b.scale_s, b.scale_f),
                   _a_column(df, model)], format="csr")
    return b.lr.predict_proba(X)[:, 1]


def pfa_ind_ability_coef(model):
    """Coefficient on the student ability term (per 1 SD of a_i)."""
    return float(model.base.lr.coef_[0][-1])


# ---------------------------------------------------------------------------
# BKT-IND (per-student prior classes)
# ---------------------------------------------------------------------------
def prior_classes(ability, train_ids, a_default):
    """Tercile cut points from training students; returns (classes, cuts)."""
    tr = np.array([ability.get(u, a_default) for u in train_ids])
    cuts = np.quantile(tr, [1 / 3, 2 / 3])
    cls = {u: int(np.searchsorted(cuts, a, side="right")) for u, a in ability.items()}
    return cls, cuts


def _unpack(x):
    # x = [L0_class0, L0_class1, L0_class2, learn, guess, slip]
    x = _clip_params(x)
    return x[:N_CLASSES], x[N_CLASSES], x[N_CLASSES + 1], x[N_CLASSES + 2]


def _skill_nll_ind(x, sequences):
    priors, learn, guess, slip = _unpack(x)
    total = 0.0
    for c, y, scored in sequences:
        mastery = priors[c]
        for obs, use in zip(y, scored):
            p_correct = mastery * (1 - slip) + (1 - mastery) * guess
            if use:
                total -= np.log(max(p_correct if obs == 1 else 1 - p_correct, EPS))
            if obs == 1:
                mastery = mastery * (1 - slip) / max(p_correct, EPS)
            else:
                mastery = mastery * slip / max(1 - p_correct, EPS)
            mastery = mastery + (1 - mastery) * learn
    return total


def fit_bkt_ind(train_groups, skill_col, classes, default_class=1):
    by_skill = {}
    for sid, g in train_groups:
        c = classes.get(sid, default_class)
        for skill, sg in g.groupby(skill_col, sort=False):
            by_skill.setdefault(str(skill), []).append(
                (c, sg.correct.astype(int).to_numpy(), sg.is_scored.astype(bool).to_numpy()))
    params = {}
    x0 = np.array([0.1, 0.2, 0.35, 0.1, 0.2, 0.1])   # low/mid/high prior, learn, guess, slip
    for skill, seqs in by_skill.items():
        if not any(m.any() for _, _, m in seqs):
            continue
        res = minimize(_skill_nll_ind, x0=x0, args=(seqs,), method="L-BFGS-B",
                       bounds=[(0.001, .999)] * (N_CLASSES + 3))
        params[skill] = _clip_params(res.x)
    pooled = np.mean(np.vstack(list(params.values())), axis=0) if params else x0
    return {"params": params, "pooled": pooled, "classes": classes, "default_class": default_class}


def predict_bkt_ind(model, groups, skill_col):
    rows = []
    for sid, g in groups:
        c = model["classes"].get(sid, model["default_class"])
        mastery = {}
        for r in g.itertuples(index=False):
            d = r._asdict(); skill = str(d[skill_col])
            priors, learn, guess, slip = _unpack(model["params"].get(skill, model["pooled"]))
            L = mastery.get(skill, priors[c])
            p = L * (1 - slip) + (1 - L) * guess
            rows.append((sid, int(d["position"]), int(d["correct"]), bool(d["is_scored"]), float(p)))
            if int(d["correct"]) == 1:
                L = L * (1 - slip) / max(p, EPS)
            else:
                L = L * slip / max(1 - p, EPS)
            mastery[skill] = L + (1 - L) * learn
    return rows
