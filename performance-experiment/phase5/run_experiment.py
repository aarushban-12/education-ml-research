from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from . import config as C
from .data import load_dataset, split_students, student_groups, skill_mapping
from .metrics import calculate_metrics
from .pfa import fit_pfa, predict_pfa
from .bkt import fit_bkt, predict_bkt, bkt_params_frame
from .neural import fit_neural, predict_neural
from .individualized import (early_ability, fit_pfa_ind, predict_pfa_ind, pfa_ind_ability_coef,
                             prior_classes, fit_bkt_ind, predict_bkt_ind)


def save_params(model, out_dir, name, args, prior_names):
    """Save fitted BKT parameters and fit diagnostics, one row per skill."""
    d = out_dir / "bkt_params"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{name}_{args.dataset}_fold{args.fold}.csv"
    bkt_params_frame(model, prior_names).to_csv(f, index=False)
    print(f"  saved parameters: {f}")


def main():
    ap = argparse.ArgumentParser(description="Run Phase 5 models on frozen Phase 4 data")
    ap.add_argument("--dataset", required=True, choices=C.DATASETS)
    ap.add_argument("--fold", type=int, required=True, help="Held-out fold (0-4)")
    ap.add_argument("--models", default="pfa,bkt,dkt,sakt",
                    help="Comma-separated: pfa,bkt,dkt,sakt,pfa_ind,bkt_ind")
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--bkt-restarts", type=int, default=0,
                    help="Extra random starts for BKT/BKT-IND (0 = original single start)")
    ap.add_argument("--bkt-bounds", choices=["wide", "tight"], default="wide",
                    help="wide = original 0.001-0.999; tight = guess<=0.3, slip<=0.1")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="Write results here instead of the main results folder")
    args = ap.parse_args()
    out_dir = args.out_dir or C.RESULTS_DIR
    bkt_kw = dict(n_restarts=args.bkt_restarts, bounds=args.bkt_bounds, seed=args.seed)
    models = [x.strip().lower() for x in args.models.split(",") if x.strip()]
    allowed = {"pfa", "bkt", "dkt", "sakt", "pfa_ind", "bkt_ind"}
    if not models or set(models) - allowed: raise ValueError(f"Models must be from {sorted(allowed)}")

    df, students, skill_col = load_dataset(args.dataset)
    train_ids, val_ids, test_ids = split_students(df, args.fold)
    train_df = df[df.user_id.isin(train_ids)].copy()
    val_df = df[df.user_id.isin(val_ids)].copy()
    test_df = df[df.user_id.isin(test_ids)].copy()
    train_groups = student_groups(df, train_ids, skill_col)
    val_groups = student_groups(df, val_ids, skill_col)
    test_groups = student_groups(df, test_ids, skill_col)
    # Skill vocabulary is learned on training students only.
    mapping = skill_mapping(train_df[skill_col].astype(str))
    # Student ability for the individualized models: each student's own
    # early-window accuracy (shrunk to the TRAINING mean). Never theta or groups.
    if {"pfa_ind", "bkt_ind"} & set(models):
        ability, a_default = early_ability(df, train_ids)

    out_dir.mkdir(parents=True, exist_ok=True)
    all_predictions=[]; summaries=[]
    for name in models:
        print(f"\n=== {args.dataset} | fold {args.fold} | {name.upper()} ===")
        meta = {}
        if name == "pfa":
            model = fit_pfa(train_df, skill_col)
            # Evaluate validation students as an independent diagnostic.
            vp = predict_pfa(model, val_df, skill_col)
            tp = predict_pfa(model, test_df, skill_col)
            val_mask = val_df.is_scored.to_numpy(bool)
            meta["validation"] = calculate_metrics(val_df.loc[val_mask, "correct"], vp[val_mask])
            base = test_df.copy(); base["probability"] = tp
            pred = base
        elif name == "pfa_ind":
            model = fit_pfa_ind(train_df, skill_col, ability, a_default)
            meta["ability_coef_per_sd"] = pfa_ind_ability_coef(model)
            vp = predict_pfa_ind(model, val_df, skill_col)
            tp = predict_pfa_ind(model, test_df, skill_col)
            val_mask = val_df.is_scored.to_numpy(bool)
            meta["validation"] = calculate_metrics(val_df.loc[val_mask, "correct"], vp[val_mask])
            pred = test_df.copy(); pred["probability"] = tp
        elif name == "bkt_ind":
            classes, cuts = prior_classes(ability, train_ids, a_default)
            meta["prior_class_cuts_logit"] = [float(c) for c in cuts]
            model = fit_bkt_ind(train_groups, skill_col, classes, **bkt_kw)
            save_params(model, out_dir, name, args, ("p0_low", "p0_mid", "p0_high"))
            vr = predict_bkt_ind(model, val_groups, skill_col)
            tr = predict_bkt_ind(model, test_groups, skill_col)
            v = pd.DataFrame(vr, columns=["user_id", "position", "target", "is_scored", "probability"])
            meta["validation"] = calculate_metrics(v.loc[v.is_scored, "target"], v.loc[v.is_scored, "probability"])
            pred = pd.DataFrame(tr, columns=["user_id", "position", "target", "is_scored", "probability"])
        elif name == "bkt":
            model = fit_bkt(train_groups, skill_col, **bkt_kw)
            save_params(model, out_dir, name, args, ("p0",))
            vr = predict_bkt(model, val_groups, skill_col)
            tr = predict_bkt(model, test_groups, skill_col)
            v = pd.DataFrame(vr, columns=["user_id", "position", "target", "is_scored", "probability"])
            meta["validation"] = calculate_metrics(v.loc[v.is_scored, "target"], v.loc[v.is_scored, "probability"])
            pred = pd.DataFrame(tr, columns=["user_id", "position", "target", "is_scored", "probability"])
        else:
            model, fit_meta = fit_neural(name, train_groups, val_groups, skill_col, mapping, args.seed)
            meta.update(fit_meta)
            vr = predict_neural(model, val_groups, skill_col, mapping)
            v = pd.DataFrame(vr, columns=["user_id", "position", "target", "is_scored", "probability"])
            meta["validation"] = calculate_metrics(v.loc[v.is_scored, "target"], v.loc[v.is_scored, "probability"])
            tr = predict_neural(model, test_groups, skill_col, mapping)
            pred = pd.DataFrame(tr, columns=["user_id", "position", "target", "is_scored", "probability"])

        # Normalize prediction columns and reattach subgroup metadata only after
        # prediction. Theta/quartiles/MCAS are never model inputs.
        if name in ("pfa", "pfa_ind"):
            pred = pred.rename(columns={"correct": "target"})
            pred["is_scored"] = pred["is_scored"].astype(bool)
            pred = pred[["user_id", "position", "target", "is_scored", "probability"]]
        pred = pred.merge(students[["user_id", "quartile", "sd_group", "theta_early"]],
                          on="user_id", how="left", validate="many_to_one")
        pred["dataset"] = args.dataset; pred["model"] = name
        pred["fold"] = args.fold; pred["seed"] = args.seed
        all_predictions.append(pred)
        scored = pred[pred.is_scored]
        overall = calculate_metrics(scored.target, scored.probability)
        summaries.append({"dataset": args.dataset, "model": name, "fold": args.fold,
                          "seed": args.seed, **overall, "validation": meta.get("validation"),
                          "fit": {k:v for k,v in meta.items() if k != "validation"}})
        print("  test metrics:", overall)

    
    # Save predictions and metrics into shared files for each
    # dataset/fold/seed combination, regardless of model.

    pdir = out_dir / "predictions"
    pdir.mkdir(parents=True, exist_ok=True)

    predictions_path = (
        pdir / f"predictions_{args.dataset}_fold{args.fold}_seed{args.seed}.parquet"
    )

    metrics_path = (
        out_dir / f"metrics_{args.dataset}_fold{args.fold}_seed{args.seed}.json"
    )

    # ----------------------------------------
    # Append/update predictions
    # ----------------------------------------

    out = pd.concat(all_predictions, ignore_index=True)
    if predictions_path.exists():
        existing_predictions = pd.read_parquet(predictions_path)

        # Remove previous results for models being rerun.
        existing_predictions = existing_predictions[
            ~existing_predictions["model"].isin(models)
        ]

        combined_predictions = pd.concat(
            [existing_predictions, out],
            ignore_index=True
        )
    else:
        combined_predictions = out

    combined_predictions.to_parquet(predictions_path, index=False)

    # ----------------------------------------
    # Append/update metrics
    # ----------------------------------------

    if metrics_path.exists():
        existing_metrics = json.loads(metrics_path.read_text())
    else:
        existing_metrics = []

    # Remove previous metric entries for models being rerun
    # in this dataset/fold/seed combination.
    existing_metrics = [
        entry for entry in existing_metrics
        if entry["model"] not in models
    ]

    combined_metrics = existing_metrics + summaries

    metrics_path.write_text(
        json.dumps(combined_metrics, indent=2, allow_nan=True)
    )

    print(f"\nUpdated predictions: {predictions_path}")
    print(f"Updated metrics:     {metrics_path}")
    print(f"Models currently saved: {sorted(combined_predictions['model'].unique())}")


if __name__ == "__main__":
    main()