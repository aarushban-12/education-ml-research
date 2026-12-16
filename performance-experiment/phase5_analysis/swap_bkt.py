"""Replace the BKT and BKT-IND results in the main results folder with a rerun
(e.g. the random-restart fits), keeping every other model untouched.

Run from performance-experiment/:
    python phase5_analysis/swap_bkt.py --new results/phase5_bkt_restarts

For each dataset and fold it:
  * backs up the current combined files to results/phase5/backup_before_bkt_swap/
  * replaces the bkt and bkt_ind rows in predictions_<ds>_fold<k>.parquet
  * replaces the bkt and bkt_ind entries in metrics_<ds>_fold<k>.json
  * copies the saved BKT parameter files to results/phase5/bkt_params/
It checks that every swapped model has the same scored rows as before, and stops
without writing anything if a file is missing or does not match.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

MODELS = ("bkt", "bkt_ind")
DATASETS = ("a09", "a17", "junyi")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--new", type=Path, required=True)
    args = ap.parse_args()
    main_dir = args.root / "results" / "phase5"
    pdir = main_dir / "predictions"
    backup = main_dir / "backup_before_bkt_swap"

    plans = []
    for ds in DATASETS:
        for k in range(5):
            old_p = pdir / f"predictions_{ds}_fold{k}.parquet"
            old_m = main_dir / f"metrics_{ds}_fold{k}.json"
            new_p = next(iter(sorted((args.new / "predictions").glob(f"predictions_{ds}_fold{k}_seed*.parquet"))), None)
            new_m = next(iter(sorted(args.new.glob(f"metrics_{ds}_fold{k}_seed*.json"))), None)
            for f, label in ((old_p, "main predictions"), (old_m, "main metrics"),
                             (new_p, "new predictions"), (new_m, "new metrics")):
                if f is None or not Path(f).exists():
                    raise SystemExit(f"Missing {label} for {ds} fold {k}: {f}. Nothing was changed.")
            plans.append((ds, k, old_p, old_m, new_p, new_m))

    # Build everything in memory and check it before writing anything.
    staged = []
    for ds, k, old_p, old_m, new_p, new_m in plans:
        old = pd.read_parquet(old_p)
        new = pd.read_parquet(new_p)
        new = new[new.model.isin(MODELS)]
        missing_cols = set(old.columns) - set(new.columns)
        if missing_cols:
            raise SystemExit(f"{new_p.name} lacks columns {sorted(missing_cols)}. Nothing was changed.")
        for m in MODELS:
            o = old[(old.model == m) & old.is_scored][["user_id", "position"]]
            n = new[(new.model == m) & new.is_scored][["user_id", "position"]]
            if len(o) != len(n) or not o.astype(str).sort_values(list(o.columns)).reset_index(drop=True).equals(
                    n.astype(str).sort_values(list(n.columns)).reset_index(drop=True)):
                raise SystemExit(f"{ds} fold {k} {m}: scored rows differ between old and new. Nothing was changed.")
        merged = pd.concat([old[~old.model.isin(MODELS)], new[old.columns]], ignore_index=True)
        mets = [e for e in json.loads(old_m.read_text()) if e["model"] not in MODELS]
        mets += [e for e in json.loads(new_m.read_text()) if e["model"] in MODELS]
        staged.append((ds, k, old_p, old_m, merged, mets))

    backup.mkdir(parents=True, exist_ok=True)
    for ds, k, old_p, old_m, merged, mets in staged:
        shutil.copy2(old_p, backup / old_p.name)
        shutil.copy2(old_m, backup / old_m.name)
        tmp = old_p.with_suffix(".swap.tmp")
        merged.to_parquet(tmp, index=False)
        tmp.replace(old_p)
        old_m.write_text(json.dumps(mets, indent=2, allow_nan=True))
        print(f"  {ds} fold {k}: replaced {', '.join(MODELS)}")

    src = args.new / "bkt_params"
    if src.exists():
        dst = main_dir / "bkt_params"
        dst.mkdir(exist_ok=True)
        for f in src.glob("*.csv"):
            shutil.copy2(f, dst / f.name)
        print(f"  copied parameter files to {dst}")
    print(f"\nDone. Originals backed up in {backup}")


if __name__ == "__main__":
    main()