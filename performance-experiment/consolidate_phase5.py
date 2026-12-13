#!/usr/bin/env python3
"""Group Phase 5 per-seed result files into one file per dataset and fold.

    predictions/predictions_a09_fold0_seed2026.parquet  ┐
    predictions/predictions_a09_fold0_seed2027.parquet  ├─>  predictions/predictions_a09_fold0.parquet
    ...                                                 ┘
    metrics_a09_fold0_seed2026.json ... seed2030.json   ──>  metrics_a09_fold0.json

Nothing is deleted. Each per-seed file is moved into an archive folder
(by_seed_archive/) only after the combined file has been written and checked.
Re-running is safe: new per-seed files (e.g. a rerun of one seed) are merged
in and replace that model+seed's old rows.

    python consolidate_phase5.py --root .            # performance-experiment/
    python consolidate_phase5.py --root . --dry-run  # show what would happen
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

PRED_RE = re.compile(r"^predictions_(?P<ds>[a-z0-9]+)_fold(?P<fold>\d+)_seed(?P<seed>\d+)\.parquet$")
MET_RE = re.compile(r"^metrics_(?P<ds>[a-z0-9]+)_fold(?P<fold>\d+)_seed(?P<seed>\d+)\.json$")
PRED_KEY = ["dataset", "model", "seed", "user_id", "position"]


def find(folder: Path, pattern: re.Pattern):
    groups = defaultdict(list)
    for p in sorted(folder.glob("*")):
        m = pattern.match(p.name)
        if m:
            groups[(m["ds"], int(m["fold"]))].append(p)
    return groups


def archive(paths, folder: Path, dry):
    dest = folder / "by_seed_archive"
    if not dry:
        dest.mkdir(exist_ok=True)
    for p in paths:
        target = dest / p.name
        if not dry:
            if target.exists():                       # same file archived earlier: keep newest
                target.unlink()
            shutil.move(str(p), str(target))


def consolidate_predictions(pdir: Path, dry: bool):
    for (ds, fold), files in sorted(find(pdir, PRED_RE).items()):
        out = pdir / f"predictions_{ds}_fold{fold}.parquet"
        parts = [pd.read_parquet(out)] if out.exists() else []
        parts += [pd.read_parquet(f) for f in files]      # per-seed files last = newest wins
        df = pd.concat(parts, ignore_index=True)

        # A model+seed present in a new per-seed file replaces the old copy entirely.
        new_ms = set()
        for f in files:
            m = pd.read_parquet(f, columns=["model", "seed"]).drop_duplicates()
            new_ms |= set(map(tuple, m.to_numpy()))
        if out.exists() and new_ms:
            old = parts[0]
            keep_old = ~old[["model", "seed"]].apply(tuple, axis=1).isin(new_ms)
            df = pd.concat([old[keep_old]] + parts[1:], ignore_index=True)

        # Checks before anything is written or moved.
        if df.duplicated(PRED_KEY).any():
            raise ValueError(f"{out.name}: duplicate rows for the same model/seed/student/position. Nothing changed.")
        if not np.isfinite(df["probability"].to_numpy(float)).all():
            raise ValueError(f"{out.name}: non-finite probabilities. Nothing changed.")
        if set(df["dataset"].astype(str)) != {ds} or set(df["fold"].astype(int)) != {fold}:
            raise ValueError(f"{out.name}: file contents do not match dataset/fold in the name.")

        summary = df.groupby(["model", "seed"]).size().unstack(fill_value=0)
        print(f"\n{out.name}: {len(df):,} rows from {len(files)} new file(s)")
        print(summary.to_string())
        if dry:
            continue
        tmp = out.with_suffix(".tmp.parquet")
        df.sort_values(["model", "seed", "user_id", "position"], kind="mergesort").to_parquet(tmp, index=False)
        if len(pd.read_parquet(tmp, columns=["seed"])) != len(df):
            raise IOError(f"{tmp.name}: written file is incomplete. Nothing archived.")
        tmp.replace(out)
        archive(files, pdir, dry)


def consolidate_metrics(mdir: Path, dry: bool):
    for (ds, fold), files in sorted(find(mdir, MET_RE).items()):
        out = mdir / f"metrics_{ds}_fold{fold}.json"
        entries = {}
        if out.exists():
            for e in json.loads(out.read_text()):
                entries[(e["model"], int(e["seed"]))] = e
        for f in files:                                  # newest per-seed file wins
            for e in json.loads(f.read_text()):
                entries[(e["model"], int(e["seed"]))] = e
        rows = sorted(entries.values(), key=lambda e: (e["model"], int(e["seed"])))
        if {e["dataset"] for e in rows} != {ds} or {int(e["fold"]) for e in rows} != {fold}:
            raise ValueError(f"{out.name}: entries do not match dataset/fold in the name.")
        print(f"{out.name}: {len(rows)} model/seed entries from {len(files)} new file(s)")
        if dry:
            continue
        out.write_text(json.dumps(rows, indent=2, allow_nan=True))
        archive(files, mdir, dry)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("."), help="performance-experiment folder")
    ap.add_argument("--dry-run", action="store_true", help="report only; write and move nothing")
    args = ap.parse_args()
    mdir = args.root.resolve() / "results" / "phase5"
    pdir = mdir / "predictions"
    print("DRY RUN: nothing will be written or moved." if args.dry_run else f"Consolidating in {mdir}")
    consolidate_predictions(pdir, args.dry_run)
    print()
    consolidate_metrics(mdir, args.dry_run)
    if not args.dry_run:
        print("\nDone. Per-seed originals are in by_seed_archive/ (safe to delete once checked).")


if __name__ == "__main__":
    main()
