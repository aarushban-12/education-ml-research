"""4.3 / 4.4: 1PL IRT with py-irt==0.1.1, fitted with several seeds.

py-irt's own .fit() prints the loss but does not return it, so we drive the
same model/guide (OneParamLog.model_hierarchical / guide_hierarchical) with our
own SVI loop. That lets us log every epoch and stop on a convergence rule.

Two fixes found while testing (v0's "jumpy loss"):
  * The ELBO is a random estimate (std ~5-10% of its value), so a rolling-mean
    rule on it fires by chance. We also log a noise-free loss, the negative
    log-likelihood at the current posterior means (nll), and apply the 0.1 % rule
    to that. Both curves are saved.
  * Fixed lr=0.1 never settles; the learning rate decays (ClippedAdam lrd), which
    is what makes the 3 seeds agree (r > 0.99).

Identification: in 1PL only (theta - b) matters, so each seed's scale can drift.
Each seed is anchored to mean item difficulty = 0 before averaging.
"""
import numpy as np
import pandas as pd
import pyro
import torch
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import ClippedAdam
from py_irt.models.one_param_logistic import OneParamLog

import config as C


def _encode(responses: pd.DataFrame, question_col: str):
    users = np.sort(responses["user_id"].unique())
    items = np.sort(responses[question_col].unique())
    u_idx = pd.Index(users).get_indexer(responses["user_id"])
    i_idx = pd.Index(items).get_indexer(responses[question_col])
    return users, items, u_idx, i_idx


def fit_once(u_idx, i_idx, y, n_users, n_items, seed):
    """One seed. Returns theta, theta_sd, b, loss_curve, converged."""
    pyro.clear_param_store()
    pyro.set_rng_seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    m = OneParamLog(priors="hierarchical", device="cpu",
                    num_items=n_items, num_models=n_users)
    svi = SVI(m.model_hierarchical, m.guide_hierarchical,
              ClippedAdam({"lr": C.IRT_LR, "lrd": C.IRT_LR_DECAY}), loss=Trace_ELBO())

    models = torch.tensor(u_idx, dtype=torch.long)
    items = torch.tensor(i_idx, dtype=torch.long)
    obs = torch.tensor(y, dtype=torch.float32)

    store = pyro.get_param_store()
    elbo, nll, converged, w = [], [], False, C.IRT_WINDOW
    for epoch in range(C.IRT_MAX_EPOCHS):
        elbo.append(svi.step(models, items, obs))
        with torch.no_grad():
            logits = store["loc_ability"][models] - store["loc_diff"][items]
            nll.append(float(torch.nn.functional.binary_cross_entropy_with_logits(
                logits, obs, reduction="sum")))
        if epoch + 1 >= max(C.IRT_MIN_EPOCHS, 2 * w):
            now, before = np.mean(nll[-w:]), np.mean(nll[-2 * w:-w])
            if abs(now - before) / abs(before) < C.IRT_TOL:
                converged = True
                break
    losses = pd.DataFrame({"epoch": np.arange(1, len(elbo) + 1), "elbo_loss": elbo, "nll": nll})

    p = pyro.get_param_store()
    theta = p["loc_ability"].detach().numpy().astype(float)
    theta_sd = p["scale_ability"].detach().numpy().astype(float)
    b = p["loc_diff"].detach().numpy().astype(float)
    shift = b.mean()                       # anchor: mean difficulty = 0
    return theta - shift, theta_sd, b - shift, losses, converged


def fit_irt(responses: pd.DataFrame, question_col: str, tag: str):
    """responses: one row per (user, question) first encounter, cols user_id, question_col, correct.

    Returns
      students: user_id, theta, theta_sd (seed-averaged)
      items:    question, difficulty
      report:   dict with seed correlations, convergence, epochs
    Loss curves are written to results/irt_loss_<tag>_seed<k>.csv.
    """
    users, item_ids, u_idx, i_idx = _encode(responses, question_col)
    y = responses["correct"].to_numpy(dtype=float)

    thetas, sds, bs, conv, epochs = [], [], [], [], []
    for s in C.IRT_SEEDS:
        th, sd, b, loss, ok = fit_once(u_idx, i_idx, y, len(users), len(item_ids), s)
        loss.to_csv(C.RESULTS_DIR / f"irt_loss_{tag}_seed{s}.csv", index=False)
        thetas.append(th); sds.append(sd); bs.append(b)
        conv.append(ok); epochs.append(len(loss))
        print(f"  [{tag}] seed {s}: {len(loss)} epochs, converged={ok}, final nll={loss['nll'].iloc[-1]:.1f}")

    T = np.vstack(thetas)
    corr = np.corrcoef(T)
    pairs = [(C.IRT_SEEDS[a], C.IRT_SEEDS[c], corr[a, c])
             for a in range(len(T)) for c in range(a + 1, len(T))]
    stab = pd.DataFrame(pairs, columns=["seed_a", "seed_b", "pearson_r"])
    stab.to_csv(C.RESULTS_DIR / f"irt_seed_stability_{tag}.csv", index=False)

    students = pd.DataFrame({
        "user_id": users,
        "theta": T.mean(axis=0),
        # combine posterior SDs across seeds (root-mean variance)
        "theta_sd": np.sqrt(np.mean(np.vstack(sds) ** 2, axis=0)),
    })
    items = pd.DataFrame({"question": item_ids, "difficulty": np.vstack(bs).mean(axis=0)})
    report = {
        "n_responses": int(len(y)),
        "n_students": int(len(users)),
        "n_items": int(len(item_ids)),
        "min_seed_corr": float(stab["pearson_r"].min()),
        "all_converged": bool(all(conv)),
        "epochs": epochs,
    }
    return students, items, report
