"""Reviewer robustness checks for the calibration finding (no retraining needed).

Run from performance-experiment/:
    python phase5_analysis/robustness_checks.py
    python phase5_analysis/robustness_checks.py --skip-irt     # parts 1 and 3 only

Writes to results/phase5_analysis/:
  1. skill_fixed_effects_calibration.csv
     Is the calibration slope driven by WHICH skills low- vs high-ability students
     practise? Interaction-level regression of (predicted - observed) on z(theta_early)
     and z(log interactions), with and without skill fixed effects. 95% CIs from a
     student-cluster bootstrap. If the slope stays negative with skill fixed effects,
     the bias is present within skills, not only between them.
  2. early_window_summary.csv and fixed_window_calibration.csv
     How long the early window is (and which rule set it), and the calibration slope
     when ability is re-estimated from a FIXED amount of early data: the first 20
     distinct main questions. These responses lie inside every student's early
     window, so scored rows (and model predictions) are unchanged.
  3. seed_calibration_slopes.csv
     Calibration slope on z(theta_early) separately for each DKT / SAKT seed.

The main analysis averages neural predictions over seeds; parts 1-2 do the same.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "phase5_analysis"))

MODELS = ["pfa", "pfa_ind", "bkt", "bkt_ind", "dkt", "sakt"]
NEURAL = ["dkt", "sakt"]
DATASETS = ["a09", "a17", "junyi"]
FIXED_N_QUESTIONS = 20
N_BOOT = 1000


# ------------------------------------------------------------------ helpers
def zstd(x):
    x = np.asarray(x, dtype=float)
    sd = x.std(ddof=0)
    return (x - x.mean()) / sd if sd > 0 else x * 0.0


def ols_slope_ci(x, a, y, rng, n_boot=N_BOOT):
    """Student-level OLS y ~ 1 + x + a; slope on x with a student bootstrap CI."""
    X = np.column_stack([np.ones(len(y)), x, a])
    beta = np.linalg.lstsq(X, y, rcond=None)[0][1]
    boots = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        boots[b] = np.linalg.lstsq(X[i], y[i], rcond=None)[0][1]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(beta), float(lo), float(hi)


def prediction_files(root):
    pdir = root / "results" / "phase5" / "predictions"
    files = sorted(pdir.glob("predictions_*_fold*.parquet"))
    combined = [f for f in files if "_seed" not in f.name]
    return combined or files


def load_scored(root, ds):
    """Read one dataset's prediction files fold by fold (keeps memory small).
    Returns (rows, seed_gaps):
      rows      - one row per scored interaction and model, probability averaged over seeds
      seed_gaps - per (model, seed, student): mean predicted, mean observed, n scored rows
    """
    cols = ["user_id", "position", "target", "is_scored", "probability", "model", "seed"]
    rows, sums = [], []
    for f in prediction_files(root):
        if not f.name.startswith(f"predictions_{ds}_"):
            continue
        d = pd.read_parquet(f, columns=cols)
        d = d[d.is_scored & d.model.isin(MODELS)].drop(columns="is_scored")
        d["user_id"] = d["user_id"].astype(str)
        sums.append(d.groupby(["model", "seed", "user_id"], observed=True)
                     .agg(p=("probability", "mean"), y=("target", "mean"), k=("target", "size"))
                     .reset_index())
        rows.append(d.groupby(["model", "user_id", "position"], observed=True)
                     .agg(p=("probability", "mean"), y=("target", "first")).reset_index())
    if not rows:
        raise SystemExit(f"No prediction files for {ds} in results/phase5/predictions/")
    return pd.concat(rows, ignore_index=True), pd.concat(sums, ignore_index=True)


def load_students(root, ds):
    st = pd.read_parquet(root / "enriched" / f"{ds}_students.parquet",
                         columns=["user_id", "z_early", "n_interactions", "early_len"])
    st["user_id"] = st["user_id"].astype(str)
    return st


def student_gaps(seed_gaps, by_seed=False):
    """Per-student mean predicted minus observed (>= 5 scored rows), averaged over seeds
    unless by_seed=True."""
    g = seed_gaps[seed_gaps.k >= 5].copy()
    g["gap"] = g.p - g.y
    if by_seed:
        return g
    return g.groupby(["model", "user_id"], as_index=False).gap.mean()


# ------------------------------------------------------- 1. skill fixed effects
def fe_slopes(rows, rng, n_boot=N_BOOT):
    """rows: user_id, r (= p - y), z, zl, skill. Returns slope on z without and with
    skill fixed effects (within-skill demeaning), each with a student-cluster bootstrap."""
    out = {}
    for label, fe in (("no_skill_fe", False), ("skill_fe", True)):
        r, z, zl = rows.r.to_numpy(float), rows.z.to_numpy(float), rows.zl.to_numpy(float)
        if fe:
            grp = rows.skill_code.to_numpy()
            def demean(v):
                s = np.bincount(grp, weights=v); n = np.bincount(grp)
                return v - (s / n)[grp]
            r, z, zl = demean(r), demean(z), demean(zl)
            X = np.column_stack([z, zl])
        else:
            X = np.column_stack([np.ones(len(r)), z, zl])
        k = X.shape[1]
        uid = rows.user_code.to_numpy()
        n_u = uid.max() + 1
        # per-student sufficient statistics: X'X (k x k) and X'r (k)
        XtX = np.zeros((n_u, k, k)); Xtr = np.zeros((n_u, k))
        for a in range(k):
            Xtr[:, a] = np.bincount(uid, weights=X[:, a] * r, minlength=n_u)
            for b in range(a, k):
                v = np.bincount(uid, weights=X[:, a] * X[:, b], minlength=n_u)
                XtX[:, a, b] = v; XtX[:, b, a] = v
        j = 1 if not fe else 0                      # position of the z coefficient
        beta = np.linalg.solve(XtX.sum(0), Xtr.sum(0))[j]
        boots = np.empty(n_boot)
        for t in range(n_boot):
            w = np.bincount(rng.integers(0, n_u, n_u), minlength=n_u).astype(float)
            boots[t] = np.linalg.solve(np.tensordot(w, XtX, 1), w @ Xtr)[j]
        lo, hi = np.quantile(boots, [0.025, 0.975])
        out[label] = (float(beta), float(lo), float(hi))
    return out


def skill_fixed_effects(root, ds, scored, st, cfg, rng):
    skill_col = cfg["skill_col"]
    inter = pd.read_parquet(root / "enriched" / f"{ds}_interactions.parquet",
                            columns=["user_id", "position", skill_col])
    inter["user_id"] = inter["user_id"].astype(str)
    avg = scored.merge(inter, on=["user_id", "position"], how="left", validate="many_to_one")
    if avg[skill_col].isna().any():
        raise SystemExit(f"{ds}: {int(avg[skill_col].isna().sum())} scored rows have no skill after the join")
    res = []
    for m, d in avg.groupby("model"):
        counts = d.groupby("user_id").size()
        keep = counts[counts >= 5].index
        d = d[d.user_id.isin(keep)].merge(st, on="user_id", how="inner")
        stu = d.drop_duplicates("user_id")
        zl_map = pd.Series(zstd(np.log(stu.n_interactions.clip(lower=1))), index=stu.user_id)
        rows = pd.DataFrame({"r": d.p - d.y, "z": d.z_early, "zl": d.user_id.map(zl_map),
                             "user_code": pd.factorize(d.user_id)[0],
                             "skill_code": pd.factorize(d[skill_col])[0]})
        o = fe_slopes(rows, rng)
        res.append({"dataset": ds, "model": m, "n_students": int(len(stu)), "n_rows": int(len(d)),
                    "slope_no_skill_fe": o["no_skill_fe"][0], "ci_low_no_fe": o["no_skill_fe"][1],
                    "ci_high_no_fe": o["no_skill_fe"][2],
                    "slope_skill_fe": o["skill_fe"][0], "ci_low_fe": o["skill_fe"][1],
                    "ci_high_fe": o["skill_fe"][2],
                    "pct_retained": 100 * o["skill_fe"][0] / o["no_skill_fe"][0]})
        print(f"  [{ds}] {m:8s} slope without skill FE {o['no_skill_fe'][0]:+.4f}, "
              f"with skill FE {o['skill_fe'][0]:+.4f} [{o['skill_fe'][1]:+.4f}, {o['skill_fe'][2]:+.4f}]")
    return res


# ------------------------------------------- 2. early window + fixed-window theta
def early_window_summary(ds, st):
    frac = np.ceil(0.40 * st.n_interactions)
    return {"dataset": ds, "n_students": int(len(st)),
            "early_len_median": float(st.early_len.median()),
            "early_len_q1": float(st.early_len.quantile(.25)),
            "early_len_q3": float(st.early_len.quantile(.75)),
            "pct_set_by_20_question_rule": float(100 * (st.early_len > frac).mean()),
            "spearman_early_len_vs_theta": float(st.early_len.rank().corr(st.z_early.rank()))}


def fixed_window_theta(root, ds, cfg, fit_irt):
    q = cfg["question_col"]
    cols = ["user_id", "position", q, "correct", "in_early_window", "is_first_encounter", "is_original"]
    d = pd.read_parquet(root / "enriched" / f"{ds}_interactions.parquet", columns=cols)
    d = d[d.in_early_window & d.is_first_encounter & d.is_original].sort_values(["user_id", "position"])
    d = d.groupby("user_id", sort=False).head(FIXED_N_QUESTIONS)
    students, _, rep = fit_irt(d[["user_id", q, "correct"]], q, f"{ds}_fixed{FIXED_N_QUESTIONS}")
    students["user_id"] = students["user_id"].astype(str)
    print(f"  [{ds}] fixed-window IRT: {rep['n_responses']} responses, min seed r = {rep['min_seed_corr']:.4f}")
    return students[["user_id", "theta"]].rename(columns={"theta": "theta_fixed"}), rep


def calibration_vs(gaps, st, theta_col, ds, label, rng):
    rows = []
    for m, g in gaps.groupby("model"):
        d = g.merge(st, on="user_id", how="inner").dropna(subset=[theta_col])
        x = zstd(d[theta_col]); a = zstd(np.log(d.n_interactions.clip(lower=1)))
        b, lo, hi = ols_slope_ci(x, a, d.gap.to_numpy(float), rng)
        rows.append({"dataset": ds, "model": m, "ability": label, "n_students": int(len(d)),
                     "slope": b, "ci_low": lo, "ci_high": hi})
    return rows


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--skip-irt", action="store_true", help="skip the fixed-window IRT refit (part 2b)")
    ap.add_argument("--datasets", default=",".join(DATASETS))
    args = ap.parse_args()
    import config as C
    out = args.root / "results" / "phase5_analysis"
    rng = np.random.default_rng(20261218)
    fe_rows, win_rows, fixed_rows, seed_rows = [], [], [], []
    fit_irt = None
    if not args.skip_irt:
        from fit_irt import fit_irt

    for ds in args.datasets.split(","):
        cfg = C.DATASETS[ds]
        print(f"\n=== {ds} ===")
        scored, seed_gaps = load_scored(args.root, ds)
        st = load_students(args.root, ds)

        print("1. skill fixed effects")
        fe_rows += skill_fixed_effects(args.root, ds, scored, st, cfg, rng)

        print("2. early window")
        win_rows.append(early_window_summary(ds, st))
        gaps = student_gaps(seed_gaps)
        fixed_rows += calibration_vs(gaps, st.assign(theta_early_z=st.z_early), "theta_early_z", ds, "early_window", rng)
        if fit_irt is not None:
            tf, rep = fixed_window_theta(args.root, ds, cfg, fit_irt)
            st2 = st.merge(tf, on="user_id", how="left")
            r = st2[["z_early", "theta_fixed"]].corr().iloc[0, 1]
            print(f"  [{ds}] r(theta_early, theta_fixed) = {r:.3f}")
            for row in calibration_vs(gaps, st2, "theta_fixed", ds, f"first_{FIXED_N_QUESTIONS}_questions", rng):
                row["r_with_theta_early"] = float(r)
                fixed_rows.append(row)

        print("3. neural seeds")
        sg = student_gaps(seed_gaps[seed_gaps.model.isin(NEURAL)], by_seed=True)
        for (m, s), g in sg.groupby(["model", "seed"]):
            d = g.merge(st, on="user_id", how="inner")
            b, lo, hi = ols_slope_ci(d.z_early.to_numpy(float), zstd(np.log(d.n_interactions.clip(lower=1))),
                                     d.gap.to_numpy(float), rng, n_boot=500)
            seed_rows.append({"dataset": ds, "model": m, "seed": int(s), "slope": b, "ci_low": lo, "ci_high": hi})

    pd.DataFrame(fe_rows).to_csv(out / "skill_fixed_effects_calibration.csv", index=False)
    pd.DataFrame(win_rows).to_csv(out / "early_window_summary.csv", index=False)
    pd.DataFrame(fixed_rows).to_csv(out / "fixed_window_calibration.csv", index=False)
    sd = pd.DataFrame(seed_rows)
    sd.to_csv(out / "seed_calibration_slopes.csv", index=False)

    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print("\n=== Skill fixed effects ===");  print(pd.DataFrame(fe_rows).to_string(index=False))
        print("\n=== Early window ===");         print(pd.DataFrame(win_rows).to_string(index=False))
        print("\n=== Fixed-window ability ==="); print(pd.DataFrame(fixed_rows).to_string(index=False))
        print("\n=== Neural seeds (range) ===")
        print(sd.groupby(["dataset", "model"]).slope.agg(["min", "max"]).to_string())
    print(f"\nSaved 4 files to {out}")


if __name__ == "__main__":
    main()
