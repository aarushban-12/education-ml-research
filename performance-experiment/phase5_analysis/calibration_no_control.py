"""Early-theta calibration slopes with and without the log-interaction-count control.

Run from performance-experiment/:
    python phase5_analysis/calibration_no_control.py
Writes results/phase5_analysis/calibration_no_control.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase5_analysis"))
from robustness_checks import load_scored, load_students, student_gaps, zstd, DATASETS  # noqa: E402


def slope_ci(X, y, rng, n_boot=2000):
    beta = np.linalg.lstsq(X, y, rcond=None)[0][1]
    boots = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        boots[b] = np.linalg.lstsq(X[i], y[i], rcond=None)[0][1]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return beta, lo, hi


def main(root=ROOT, datasets=DATASETS):
    rng = np.random.default_rng(20261220)
    rows = []
    for ds in datasets:
        _, seed_gaps = load_scored(root, ds)
        gaps = student_gaps(seed_gaps)
        st = load_students(root, ds)
        for m, g in gaps.groupby("model"):
            d = g.merge(st, on="user_id", how="inner")
            y = d.gap.to_numpy(float)
            z = d.z_early.to_numpy(float)
            zl = zstd(np.log(d.n_interactions.clip(lower=1)))
            one = np.ones(len(y))
            b1, l1, h1 = slope_ci(np.column_stack([one, z, zl]), y, rng)
            b0, l0, h0 = slope_ci(np.column_stack([one, z]), y, rng)
            rows.append({"dataset": ds, "model": m, "n_students": len(d),
                         "slope_with_control": b1, "ci_low_with": l1, "ci_high_with": h1,
                         "slope_no_control": b0, "ci_low_no": l0, "ci_high_no": h0})
            print(f"[{ds}] {m:8s} with control {b1:+.4f}   without {b0:+.4f} [{l0:+.4f}, {h0:+.4f}]")
    out = root / "results" / "phase5_analysis" / "calibration_no_control.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("Saved", out)


if __name__ == "__main__":
    main()