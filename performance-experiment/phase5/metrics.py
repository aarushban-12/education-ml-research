import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score, log_loss


def calculate_metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    if len(y) == 0:
        return {"n": 0, "auc": np.nan, "brier": np.nan, "accuracy": np.nan, "log_loss": np.nan}
    auc = roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan
    return {"n": int(len(y)), "auc": float(auc),
            "brier": float(brier_score_loss(y, p)),
            "accuracy": float(accuracy_score(y, p >= 0.5)),
            "log_loss": float(log_loss(y, p, labels=[0, 1]))}
