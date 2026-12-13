"""Performance Factors Analysis (Pavlik, Cen & Koedinger, 2009) with per-skill rates.

    logit P(correct) = b0 + beta_k + (gamma + gamma_k) * s + (rho + rho_k) * f

  k        = skill of the current interaction
  s, f     = the student's strictly-prior correct / incorrect attempts on skill k
             (prior_correct_skill / prior_incorrect_skill from Phase 4; they include
             early-window and scaffolding rows, never the current response)
  beta_k   = skill easiness
  gamma_k  = skill-specific learning from success   } standard PFA
  rho_k    = skill-specific learning from failure   }
  gamma,rho= shared rates. With L2 regularization the per-skill terms are
             deviations from these, so skills with little data shrink toward the
             shared rate, and skills never seen in training use it directly.

Counts are divided by their training-set SD (not centred, so 0 still means
"no prior practice"). This only changes the scale of the coefficients, not the model.
"""
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression

C_REG = 1.0          # inverse L2 strength (same as the previous version)
MAX_ITER = 2000


class PFAModel:
    def __init__(self, skill_index, scale_s, scale_f, lr):
        self.skill_index = skill_index      # skill -> column offset 0..K-1
        self.scale_s, self.scale_f = scale_s, scale_f
        self.lr = lr

    @property
    def n_skills(self):
        return len(self.skill_index)


def _design(df, skill_col, skill_index, scale_s, scale_f):
    """Sparse design: [s, f | skill one-hot | skill x s | skill x f]."""
    n, K = len(df), len(skill_index)
    s = df["prior_correct_skill"].to_numpy(float) / scale_s
    f = df["prior_incorrect_skill"].to_numpy(float) / scale_f
    k = df[skill_col].astype(str).map(skill_index).to_numpy()
    known = ~np.isnan(k.astype(float))
    rows = np.flatnonzero(known)
    kk = k[known].astype(int)

    shared = sp.csr_matrix(np.column_stack([s, f]))
    onehot = sp.csr_matrix((np.ones(len(rows)), (rows, kk)), shape=(n, K))
    s_k = sp.csr_matrix((s[known], (rows, kk)), shape=(n, K))
    f_k = sp.csr_matrix((f[known], (rows, kk)), shape=(n, K))
    return sp.hstack([shared, onehot, s_k, f_k], format="csr")


def fit_pfa(train_df, skill_col):
    train = train_df.loc[train_df.is_scored].copy()
    if train.empty:
        raise ValueError("No scored training rows for PFA")
    skills = sorted(train[skill_col].astype(str).unique())
    skill_index = {sk: i for i, sk in enumerate(skills)}
    scale_s = float(train["prior_correct_skill"].std()) or 1.0
    scale_f = float(train["prior_incorrect_skill"].std()) or 1.0

    X = _design(train, skill_col, skill_index, scale_s, scale_f)
    y = train["correct"].astype(int).to_numpy()
    lr = LogisticRegression(C=C_REG, max_iter=MAX_ITER, solver="lbfgs")
    lr.fit(X, y)
    if lr.n_iter_[0] >= MAX_ITER:
        print(f"  WARNING: PFA did not converge in {MAX_ITER} iterations")
    return PFAModel(skill_index, scale_s, scale_f, lr)


def predict_pfa(model, df, skill_col):
    X = _design(df, skill_col, model.skill_index, model.scale_s, model.scale_f)
    return model.lr.predict_proba(X)[:, 1]


def skill_rates(model):
    """Per-skill coefficients on the original count scale (for reporting)."""
    K = model.n_skills
    w = model.lr.coef_[0]
    g, r = w[0], w[1]
    out = []
    for sk, i in model.skill_index.items():
        out.append({"skill": sk,
                    "easiness": model.lr.intercept_[0] + w[2 + i],
                    "gamma_success": (g + w[2 + K + i]) / model.scale_s,
                    "rho_failure": (r + w[2 + 2 * K + i]) / model.scale_f})
    return out