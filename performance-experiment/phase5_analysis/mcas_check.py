#!/usr/bin/env python3
"""Individualization check against an independent ability measure (A17 MCAS).

Early-window theta shares responses with the individualized models' ability term,
and all-data theta shares responses with the calibration outcome. MCAS is a state
test score that is independent of both, so it gives a clean test of whether
individualization reduces ability-dependent calibration bias.

For each A17 model:  calibration_gap ~ z(MCAS) + z(log total interactions)
Paired bootstrap of students for PFA vs PFA-IND and BKT vs BKT-IND.

    python phase5_analysis/mcas_check.py --root .
Output: results/phase5_analysis/mcas_calibration_check.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ["pfa", "pfa_ind", "bkt", "bkt_ind", "dkt", "sakt"]
PAIRS = [("pfa", "pfa_ind"), ("bkt", "bkt_ind")]


def zs(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std()


def slope(x, a, y):
    X = np.column_stack([np.ones(len(y)), x, a])
    return np.linalg.lstsq(X, y, rcond=None)[0][1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()
    out_dir = args.root / "results" / "phase5_analysis"

    s = pd.read_csv(out_dir / "student_metrics_by_seed.csv",
                    usecols=["dataset", "model", "seed", "user_id", "n_scored",
                             "n_interactions", "prob_sum", "target_sum"],
                    dtype={"user_id": str, "dataset": str, "model": str}, low_memory=False)
    s = s[(s.dataset == "a17") & s.model.isin(MODELS)].copy()
    missing = [m for m in MODELS if m not in set(s.model)]
    if missing:
        raise SystemExit(f"student_metrics_by_seed.csv has no A17 rows for {missing}. "
                         "The file is incomplete: rerun analyze_phase5.py, then this script.")
    s["gap"] = (s.prob_sum - s.target_sum) / s.n_scored
    s = s.groupby(["model", "user_id"], as_index=False).agg(
        gap=("gap", "mean"), n=("n_interactions", "first"), ns=("n_scored", "first"))
    s = s[s.ns >= 5]

    # MCAS from the frozen Phase 4 table (placeholder codes already set to missing).
    st = pd.read_parquet(args.root / "enriched" / "a17_students.parquet", columns=["user_id", "MCAS"])
    st["user_id"] = st["user_id"].astype(str)          # match the CSV's string ids
    s = s.merge(st, on="user_id", how="inner").dropna(subset=["MCAS"])
    lost = [m for m in MODELS if m not in set(s.model)]
    if lost:
        raise SystemExit(f"No students left for {lost} after matching MCAS: check user_id formats.")
    counts = s.groupby("model").user_id.nunique()
    print("Students with MCAS per model:", counts.to_dict())

    wide = s.pivot(index="user_id", columns="model", values="gap").dropna()
    cov = s.drop_duplicates("user_id").set_index("user_id").loc[wide.index]
    x, a = zs(cov.MCAS), zs(np.log(cov.n))
    n = len(wide)
    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, n, (args.bootstrap, n))
    print(f"A17 students with MCAS and >=5 scored rows, all models present: {n}\n")

    rows, boots = [], {}
    for m in [m for m in MODELS if m in wide]:
        y = wide[m].to_numpy()
        boots[m] = np.array([slope(x[i], a[i], y[i]) for i in idx])
        lo, hi = np.quantile(boots[m], [.025, .975])
        rows.append({"comparison": m, "slope_per_sd_mcas": slope(x, a, y), "ci_low": lo, "ci_high": hi})

    for m1, m2 in PAIRS:
        if m1 in wide and m2 in wide:
            b1, b2 = slope(x, a, wide[m1].to_numpy()), slope(x, a, wide[m2].to_numpy())
            diff = boots[m1] - boots[m2]
            red = 1 - boots[m2] / boots[m1]
            rows.append({"comparison": f"{m1} - {m2}", "slope_per_sd_mcas": b1 - b2,
                         "ci_low": np.quantile(diff, .025), "ci_high": np.quantile(diff, .975),
                         "reduction_pct": 100 * (1 - b2 / b1),
                         "reduction_ci_low": 100 * np.quantile(red, .025),
                         "reduction_ci_high": 100 * np.quantile(red, .975)})

    res = pd.DataFrame(rows)
    res["n_students"] = n
    res.to_csv(out_dir / "mcas_calibration_check.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.round(4).to_string(index=False))
    print(f"\nSaved {out_dir / 'mcas_calibration_check.csv'}")


if __name__ == "__main__":
    main()