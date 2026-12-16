"""Compare the original BKT / BKT-IND results with a rerun (random restarts and/or
tight bounds), and say whether the paper's BKT numbers need updating.

Run from performance-experiment/ after the reruns:
    python phase5_analysis/compare_bkt.py --new results/phase5_bkt_restarts
    python phase5_analysis/compare_bkt.py --new results/phase5_bkt_tight

Prints (and saves to <new>/bkt_comparison.csv):
  * parameter diagnostics: % of skills where restarts found a better fit,
    % with guess > 0.3, slip > 0.3, and degenerate fits (guess + slip >= 1)
  * old vs new AUC, log loss, ECE and early-theta calibration slope (95% CI)
  * a verdict per dataset/model: NEGLIGIBLE (keep current results) or UPDATE
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss

MODELS = ("bkt", "bkt_ind")
AUC_TOL = 0.002          # |change in AUC| that still counts as negligible
N_BOOT = 500


def load_preds(folder: Path) -> pd.DataFrame:
    files = sorted((folder / "predictions").glob("predictions_*.parquet"))
    if not files:
        raise SystemExit(f"No prediction files in {folder / 'predictions'}")
    cols = ["user_id", "position", "target", "is_scored", "probability", "theta_early",
            "dataset", "model", "fold", "seed"]
    frames = []
    for f in files:
        d = pd.read_parquet(f, columns=cols)
        frames.append(d[d.model.isin(MODELS)])
    d = pd.concat(frames, ignore_index=True)
    # BKT is deterministic per fold: keep one seed if several were saved.
    first = d.groupby(["dataset", "model", "fold"]).seed.transform("min")
    d = d[d.seed == first]
    d["user_id"] = d["user_id"].astype(str)
    return d


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return total


def calibration_slope(d: pd.DataFrame, rng) -> tuple[float, float, float]:
    """Slope of per-student calibration gap on z(early theta), controlling for z(log n)."""
    n = d.groupby("user_id").size().rename("n_rows")
    s = d[d.is_scored].groupby("user_id").agg(p=("probability", "mean"), y=("target", "mean"),
                                              k=("target", "size"), theta=("theta_early", "first"))
    s = s.join(n)
    s = s[s.k >= 5]
    gap = (s.p - s.y).to_numpy()
    z = ((s.theta - s.theta.mean()) / s.theta.std()).to_numpy()
    ln = np.log(s.n_rows.to_numpy())
    zl = (ln - ln.mean()) / ln.std() if ln.std() > 0 else np.zeros_like(ln)
    X = np.column_stack([np.ones_like(z), z, zl])

    def beta(idx):
        return np.linalg.lstsq(X[idx], gap[idx], rcond=None)[0][1]

    all_idx = np.arange(len(z))
    boots = [beta(rng.integers(0, len(z), len(z))) for _ in range(N_BOOT)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(beta(all_idx)), float(lo), float(hi)


def metrics(d: pd.DataFrame, rng) -> dict:
    sc = d[d.is_scored]
    y, p = sc.target.to_numpy(float), np.clip(sc.probability.to_numpy(float), 1e-6, 1 - 1e-6)
    slope, lo, hi = calibration_slope(d, rng)
    return {"auc": roc_auc_score(y, p), "log_loss": log_loss(y, p), "ece": ece(y, p),
            "cal_slope": slope, "cal_lo": lo, "cal_hi": hi}


def param_diagnostics(folder: Path) -> pd.DataFrame:
    files = sorted((folder / "bkt_params").glob("*.csv"))
    if not files:
        print("  (no saved parameter files found)")
        return pd.DataFrame()
    rows = []
    for f in files:
        model, rest = f.stem.split("_fold")[0].rsplit("_", 1)
        p = pd.read_csv(f)
        improved = (p.nll_default - p.nll_best) > 1e-3 * p.nll_default.abs().clip(lower=1)
        rows.append({"model": model, "dataset": rest, "fold": int(f.stem.split("_fold")[1]),
                     "n_skills": len(p),
                     "pct_restart_improved": 100 * improved.mean(),
                     "pct_guess_gt_0.3": 100 * (p.guess > 0.3).mean(),
                     "pct_slip_gt_0.3": 100 * (p.slip > 0.3).mean(),
                     "pct_degenerate": 100 * ((p.guess + p.slip) >= 1).mean()})
    r = pd.DataFrame(rows)
    return r.groupby(["dataset", "model"]).agg(
        n_skills=("n_skills", "mean"),
        **{c: (c, "mean") for c in r.columns if c.startswith("pct_")}).round(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--new", type=Path, required=True, help="Folder written by run_experiment --out-dir")
    args = ap.parse_args()
    rng = np.random.default_rng(2026)

    print("\n=== Parameter diagnostics (new fits, averaged over folds) ===")
    diag = param_diagnostics(args.new)
    if not diag.empty:
        print(diag.to_string())

    old = load_preds(args.root / "results" / "phase5")
    new = load_preds(args.new)
    rows = []
    for (ds, m), dn in new.groupby(["dataset", "model"]):
        do = old[(old.dataset == ds) & (old.model == m)]
        if do.empty:
            print(f"  no original predictions for {ds}/{m}; skipped")
            continue
        folds = sorted(dn.fold.unique())
        do = do[do.fold.isin(folds)]
        mo, mn = metrics(do, rng), metrics(dn, rng)
        same_rows = do.merge(dn, on=["user_id", "position", "fold"], suffixes=("_old", "_new"))
        mad = float((same_rows.probability_old - same_rows.probability_new).abs().mean())
        negligible = (abs(mn["auc"] - mo["auc"]) <= AUC_TOL
                      and mo["cal_lo"] <= mn["cal_slope"] <= mo["cal_hi"])
        rows.append({"dataset": ds, "model": m, "folds": len(folds),
                     "auc_old": mo["auc"], "auc_new": mn["auc"],
                     "logloss_old": mo["log_loss"], "logloss_new": mn["log_loss"],
                     "ece_old": mo["ece"], "ece_new": mn["ece"],
                     "slope_old": mo["cal_slope"], "slope_old_ci": f"[{mo['cal_lo']:.3f}, {mo['cal_hi']:.3f}]",
                     "slope_new": mn["cal_slope"], "slope_new_ci": f"[{mn['cal_lo']:.3f}, {mn['cal_hi']:.3f}]",
                     "mean_abs_prob_change": mad,
                     "verdict": "NEGLIGIBLE" if negligible else "UPDATE"})
    out = pd.DataFrame(rows)
    print("\n=== Original vs rerun (scored rows, pooled over folds) ===")
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(out.to_string(index=False))
    out.to_csv(args.new / "bkt_comparison.csv", index=False)
    if diag is not None and not diag.empty:
        diag.to_csv(args.new / "bkt_param_diagnostics.csv")
    print(f"\nSaved {args.new / 'bkt_comparison.csv'}")
    if (out.verdict == "UPDATE").any():
        print("\nAt least one row changed beyond the tolerance: the BKT results in the paper need updating.")
    else:
        print("\nAll rows NEGLIGIBLE: keep the current BKT results; report the check in one sentence.")


if __name__ == "__main__":
    main()