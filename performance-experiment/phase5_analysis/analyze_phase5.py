#!/usr/bin/env python3
"""
Post-training Phase 5 evaluation.

Reads frozen Phase 4 student metadata and saved Phase 5 interaction predictions.
Does not train models or alter source predictions.
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata


DATASETS = ("a09", "a17", "junyi")
# Individualization experiment models are included when their predictions exist;
# the audit lists them with 0 folds until they have been run.
MODELS = ("pfa", "pfa_ind", "bkt", "bkt_ind", "dkt", "sakt")
PRED_REQUIRED = {
    "user_id", "position", "target", "is_scored", "probability",
    "dataset", "model", "fold", "seed"
}
STUDENT_REQUIRED = {
    "user_id", "theta_early", "theta_all", "z_early", "quartile",
    "sd_group", "early_accuracy", "n_interactions"
}
EPS_MODEL = 1e-7
EPS_BASELINE = 0.01
# Columns that run_experiment.py copied into the prediction files at prediction
# time. The analysis takes these from the frozen Phase 4 student table instead,
# after checking they agree (a stale copy would silently use old groups).
PRED_COPIED_META = ("quartile", "sd_group", "theta_early")
OPTIONAL_THETAS = ("theta_early_allrows",)   # A09/A17 scaffolding sensitivity


def safe_auc(y, p):
    y = np.asarray(y, dtype=int)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return np.nan
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def ece_score(y, p, n_bins=10):
    """Expected calibration error using equal-width probability bins."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(y) == 0:
        return np.nan
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(y)
    ece = 0.0
    for b in range(n_bins):
        if b == n_bins - 1:
            mask = (p >= edges[b]) & (p <= edges[b + 1])
        else:
            mask = (p >= edges[b]) & (p < edges[b + 1])
        if mask.any():
            ece += mask.sum() / total * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def row_losses(frame):
    y = frame["target"].to_numpy(dtype=float)
    p = np.clip(frame["probability"].to_numpy(dtype=float), EPS_MODEL, 1 - EPS_MODEL)
    base = np.clip(frame["early_accuracy"].to_numpy(dtype=float),
                   EPS_BASELINE, 1 - EPS_BASELINE)
    model_ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    base_ll = -(y * np.log(base) + (1 - y) * np.log(1 - base))
    p_sym = np.clip(p, EPS_BASELINE, 1 - EPS_BASELINE)   # same clip as the baseline
    model_ll_sym = -(y * np.log(p_sym) + (1 - y) * np.log(1 - p_sym))
    model_brier = (y - p) ** 2
    base_brier = (y - base) ** 2
    out = frame[["user_id", "dataset", "model", "fold", "seed"]].copy()
    out["model_log_loss_sym"] = model_ll_sym
    out["model_log_loss"] = model_ll
    out["baseline_log_loss"] = base_ll
    out["model_brier"] = model_brier
    out["baseline_brier"] = base_brier
    return out


def student_scores(frame):
    """Per-student skill scores for one dataset/model/seed."""
    losses = row_losses(frame)
    extra = {c: (c, "first") for c in OPTIONAL_THETAS if c in frame.columns}
    meta = frame.groupby("user_id", as_index=False).agg(
        **extra,
        theta_early=("theta_early", "first"),
        z_early=("z_early", "first"),
        theta_all=("theta_all", "first"),
        early_accuracy=("early_accuracy", "first"),
        n_interactions=("n_interactions", "first"),
        quartile=("quartile", "first"),
        sd_group=("sd_group", "first"),
        n_scored=("position", "size"),
    )
    losses["probability"] = frame["probability"].to_numpy(float)
    losses["target"] = frame["target"].to_numpy(float)
    agg = losses.groupby("user_id", as_index=False).agg(
        model_ll_sum=("model_log_loss", "sum"),
        base_ll_sum=("baseline_log_loss", "sum"),
        prob_sum=("probability", "sum"),
        target_sum=("target", "sum"),
        model_log_loss=("model_log_loss", "mean"),
        model_log_loss_sym=("model_log_loss_sym", "mean"),
        baseline_log_loss=("baseline_log_loss", "mean"),
        model_brier=("model_brier", "mean"),
        baseline_brier=("baseline_brier", "mean"),
    )
    out = meta.merge(agg, on="user_id", validate="one_to_one")
    # Difference form (nats per scored row). Unlike the ratio it cannot explode
    # when a student's baseline loss is tiny.
    out["logloss_improvement"] = out["baseline_log_loss"] - out["model_log_loss"]
    out["logloss_skill_symclip"] = 1.0 - out["model_log_loss_sym"] / out["baseline_log_loss"].replace(0, np.nan)
    out["logloss_skill"] = 1.0 - out["model_log_loss"] / out["baseline_log_loss"].replace(0, np.nan)
    out["brier_skill"] = 1.0 - out["model_brier"] / out["baseline_brier"].replace(0, np.nan)
    # Calibration-in-the-large per student: + = model over-predicts correctness.
    out["calibration_gap"] = (out["prob_sum"] - out["target_sum"]) / out["n_scored"]
    out["log_n_interactions"] = np.log(out["n_interactions"].clip(lower=1))
    out["eligible_per_student"] = out["n_scored"] >= 5
    return out


def pooled_metrics(frame):
    y = frame["target"].to_numpy(dtype=int)
    p = np.clip(frame["probability"].to_numpy(dtype=float), EPS_MODEL, 1 - EPS_MODEL)
    from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
    result = {
        "n_rows": int(len(frame)),
        "n_students": int(frame["user_id"].nunique()),
        "auc": safe_auc(y, p),
        "brier": float(brier_score_loss(y, p)) if len(y) else np.nan,
        "accuracy": float(accuracy_score(y, p >= 0.5)) if len(y) else np.nan,
        "log_loss": float(log_loss(y, p, labels=[0, 1])) if len(y) else np.nan,
        "ece_10": ece_score(y, p, 10),
    }
    ss = student_scores(frame)
    ss = ss[ss["eligible_per_student"]]
    result["n_students_per_student_analysis"] = int(len(ss))
    result["mean_logloss_skill"] = float(ss["logloss_skill"].mean()) if len(ss) else np.nan
    result["sd_logloss_skill"] = float(ss["logloss_skill"].std(ddof=1)) if len(ss) > 1 else np.nan
    result["mean_brier_skill"] = float(ss["brier_skill"].mean()) if len(ss) else np.nan
    return result


def apply_sd_merges(frame, merge_map):
    out = frame.copy()
    out["sd_group_plot"] = out["sd_group"].astype(int)
    out["sd_group_plot"] = out["sd_group_plot"].replace(merge_map)
    return out


def load_merge_rules(root):
    """Prefer the Phase 4 generated merge file; fall back to the pre-set plan."""
    path = root / "results" / "group_merges.csv"
    rules = {}
    if path.exists():
        try:
            m = pd.read_csv(path)
            for ds in DATASETS:
                sub = m[m["dataset"] == ds]
                rules[ds] = {int(r.group): int(r.merge_into) for r in sub.itertuples()}
        except Exception as exc:
            warnings.warn(f"Could not parse {path}: {exc}; using pre-registered fallback.")
    # Fixed plan's expected outer-bin merges if no generated rule is present.
    for ds in DATASETS:
        rules.setdefault(ds, {})
    rules["a09"].setdefault(4, 3)
    rules["a17"].setdefault(-4, -3)
    return rules


def load_students(root, ds):
    path = root / "enriched" / f"{ds}_students.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing frozen student table: {path}")
    st = pd.read_parquet(path)
    missing = STUDENT_REQUIRED - set(st.columns)
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {sorted(missing)}")
    keep = list(STUDENT_REQUIRED)
    # Preserve optional useful variables if present.
    for col in ("fold", "val_bucket", "theta_early_sd", "p_in_quartile", "p_in_sd_group") + OPTIONAL_THETAS:
        if col in st.columns:
            keep.append(col)
    st = st[keep].drop_duplicates("user_id")
    if st["user_id"].duplicated().any():
        raise ValueError(f"Duplicate user_id values in {path}")
    return st


COMBINED_RE = re.compile(r"^predictions_(?P<ds>[a-z0-9]+)_fold(?P<fold>\d+)\.parquet$")
PER_SEED_RE = re.compile(r"^predictions_(?P<ds>[a-z0-9]+)_fold(?P<fold>\d+)_seed(?P<seed>\d+)\.parquet$")


def prediction_files(root):
    """The prediction files to analyse: one combined file per dataset and fold,
    as written by consolidate_phase5.py.

    Ignored: by_seed_archive/ (a subfolder), leftover *.tmp.parquet files and
    anything else not named predictions_<ds>_fold<k>.parquet.
    A per-seed file next to a combined file means a run was not consolidated yet;
    the script stops instead of guessing which copy is current.
    """
    pdir = root / "results" / "phase5" / "predictions"
    names = sorted(p.name for p in pdir.glob("*.parquet"))
    combined = {(m["ds"], int(m["fold"])): pdir / n
                for n in names if (m := COMBINED_RE.match(n))}
    per_seed = [(m["ds"], int(m["fold"]), n) for n in names if (m := PER_SEED_RE.match(n))]
    if per_seed:
        if combined:
            listed = ", ".join(n for *_, n in per_seed[:5])
            raise ValueError(
                f"{len(per_seed)} per-seed prediction file(s) have not been consolidated "
                f"(e.g. {listed}). Run: python consolidate_phase5.py --root .")
        # Nothing consolidated yet: fall back to the per-seed files.
        files = [(ds, fold, pdir / n) for ds, fold, n in per_seed]
    else:
        files = [(ds, fold, p) for (ds, fold), p in sorted(combined.items())]
    if not files:
        raise FileNotFoundError(
            f"No prediction files found in {pdir}. Expected predictions_<dataset>_fold<k>.parquet.")
    unknown = sorted({ds for ds, _, _ in files} - set(DATASETS))
    if unknown:
        raise ValueError(f"Prediction files for unexpected datasets: {unknown}")
    for ds in DATASETS:
        folds = sorted({f for d, f, _ in files if d == ds})
        if folds != list(range(5)):
            print(f"WARNING: {ds} prediction files cover folds {folds}, expected 0-4.")
    return files


def load_predictions(root):
    frames = []
    files = prediction_files(root)
    print(f"  reading {len(files)} prediction file(s)")
    for file_ds, file_fold, path in files:
        import pyarrow.parquet as pq
        available = set(pq.ParquetFile(path).schema.names)
        wanted = [c for c in list(PRED_REQUIRED) + list(PRED_COPIED_META) if c in available]
        df = pd.read_parquet(path, columns=wanted)   # skip unused columns (Junyi is large)
        missing = PRED_REQUIRED - set(df.columns)
        if missing:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
        df = df[df["is_scored"].astype(bool)].copy()
        if df.empty:
            continue
        df["dataset"] = df["dataset"].astype(str)
        df["model"] = df["model"].astype(str).str.lower()
        df["seed"] = pd.to_numeric(df["seed"], errors="raise").astype(int)
        df["fold"] = pd.to_numeric(df["fold"], errors="raise").astype(int)
        df["target"] = pd.to_numeric(df["target"], errors="raise").astype(np.int8)
        df["probability"] = pd.to_numeric(df["probability"], errors="raise").astype(np.float32)
        df["position"] = pd.to_numeric(df["position"], errors="raise").astype(np.int32)
        df = df.drop(columns=["is_scored"])
        if set(df["dataset"]) != {file_ds} or set(df["fold"]) != {file_fold}:
            raise ValueError(f"{path.name}: contents are not all dataset={file_ds}, fold={file_fold}.")
        if not df["target"].isin([0, 1]).all():
            raise ValueError(f"Non-binary target in {path.name}")
        if not np.isfinite(df["probability"]).all():
            raise ValueError(f"Non-finite probability in {path.name}")
        if ((df["probability"] < 0) | (df["probability"] > 1)).any():
            raise ValueError(f"Probability outside [0,1] in {path.name}")
        frames.append(df)
    if not frames:
        raise ValueError("Prediction files exist, but contain no scored rows.")
    pred = pd.concat(frames, ignore_index=True)
    keys = ["dataset", "model", "seed", "user_id", "position"]
    dup = pred.duplicated(keys, keep=False)
    if dup.any():
        sample = pred.loc[dup, keys].head(5).to_dict("records")
        raise ValueError(
            "Duplicate scored predictions found for the same dataset/model/seed/student/position. "
            f"Do not combine multiple copies of the same run. Examples: {sample}"
        )
    return pred


def attach_student_metadata(pred, students_by_ds):
    chunks = []
    for ds, sub in pred.groupby("dataset", sort=False):
        if ds not in students_by_ds:
            raise ValueError(f"Unexpected dataset in predictions: {ds}")
        st = students_by_ds[ds]
        copied = [c for c in PRED_COPIED_META if c in sub.columns]
        if copied:
            chk = (sub[["user_id"] + copied].drop_duplicates("user_id")
                   .merge(st[["user_id"] + copied], on="user_id", suffixes=("_pred", "_frozen")))
            for c in copied:
                a, b = chk[f"{c}_pred"], chk[f"{c}_frozen"]
                bad = ~np.isclose(a.astype(float), b.astype(float), atol=1e-9)
                if bad.any():
                    raise ValueError(
                        f"{ds}: {int(bad.sum())} students have a different {c} in the prediction "
                        "files than in the frozen students table. The predictions were made "
                        "against an older Phase 4 run; rerun Phase 5 or regenerate the table.")
            sub = sub.drop(columns=copied)
        # The fold a student was tested in must be the frozen fold.
        if "fold" in st.columns:
            f = sub[["user_id", "fold"]].drop_duplicates().merge(
                st[["user_id", "fold"]], on="user_id", suffixes=("_pred", "_frozen"))
            if (f.fold_pred != f.fold_frozen).any():
                raise ValueError(f"{ds}: some students were tested in a fold other than their frozen fold.")
        st = st.drop(columns=[c for c in ("fold", "val_bucket") if c in st.columns])
        merged = sub.merge(st, on="user_id", how="left", validate="many_to_one")
        required = ["theta_early", "z_early", "theta_all", "quartile",
                    "sd_group", "early_accuracy", "n_interactions"]
        if merged[required].isna().any().any():
            bad = merged.loc[merged[required].isna().any(axis=1), "user_id"].nunique()
            raise ValueError(f"{ds}: {bad} prediction students lack Phase 4 student metadata.")
        chunks.append(merged)
    return pd.concat(chunks, ignore_index=True)


def audit_runs(pred):
    rows = []
    for ds in DATASETS:
        for model in MODELS:
            sub = pred[(pred.dataset == ds) & (pred.model == model)]
            folds = sorted(sub.fold.unique().tolist())
            seeds = sorted(sub.seed.unique().tolist())
            fold_seed = sub[["fold", "seed"]].drop_duplicates()
            missing_folds = sorted(set(range(5)) - set(folds))
            rows.append({
                "dataset": ds, "model": model,
                "n_folds_present": len(folds), "folds_present": ",".join(map(str, folds)),
                "missing_folds": ",".join(map(str, missing_folds)),
                "n_seeds_present": len(seeds), "seeds_present": ",".join(map(str, seeds)),
                "n_fold_seed_runs": len(fold_seed),
                "complete_5_folds_for_each_seed": bool(
                    len(fold_seed) > 0 and all(
                        set(sub.loc[sub.seed == seed, "fold"].unique()) == set(range(5))
                        for seed in seeds
                    )
                ),
                "n_scored_rows": int(len(sub)),
                "n_test_students": int(sub.user_id.nunique()),
            })
    return pd.DataFrame(rows)


def summarize_seed_results(pred, merge_rules):
    overall_rows, student_rows, group_rows = [], [], []
    for (ds, model, seed), sub in pred.groupby(["dataset", "model", "seed"], sort=True):
        overall_rows.append({"dataset": ds, "model": model, "seed": int(seed), **pooled_metrics(sub)})
        ss = student_scores(sub)
        ss.insert(0, "seed", int(seed))
        ss.insert(0, "model", model)
        ss.insert(0, "dataset", ds)
        student_rows.append(ss)

        work = apply_sd_merges(sub, merge_rules.get(ds, {}))
        for group_type, group_col in (("quartile", "quartile"), ("sd_group", "sd_group_plot")):
            for group, g in work.groupby(group_col, sort=True):
                m = pooled_metrics(g)
                # For group skill-score means, average student scores, excluding <5 rows.
                gs = student_scores(g)
                gs = gs[gs.eligible_per_student]
                rl = row_losses(g)
                group_rows.append({
                    "dataset": ds, "model": model, "seed": int(seed),
                    "group_type": group_type, "group": int(group),
                    **{k: m[k] for k in ("n_rows", "n_students", "auc", "ece_10")},
                    "mean_logloss_skill": float(gs.logloss_skill.mean()) if len(gs) else np.nan,
                    "sd_logloss_skill": float(gs.logloss_skill.std(ddof=1)) if len(gs) > 1 else np.nan,
                    "mean_brier_skill": float(gs.brier_skill.mean()) if len(gs) else np.nan,
                    "median_logloss_skill": float(gs.logloss_skill.median()) if len(gs) else np.nan,
                    # Ratio of sums: one skill score for the whole group, not dominated
                    # by a few students whose baseline loss is near zero.
                    "pooled_logloss_skill": float(1 - rl.model_log_loss.sum() / rl.baseline_log_loss.sum()),
                    "mean_logloss_improvement": float(gs.logloss_improvement.mean()) if len(gs) else np.nan,
                    # Calibration-in-the-large: + = over-predicts correctness for this group.
                    "calibration_gap": float(g.probability.mean() - g.target.mean()),
                })
    return (pd.DataFrame(overall_rows), pd.concat(student_rows, ignore_index=True),
            pd.DataFrame(group_rows))


def ols_beta(x_theta, x_activity, y):
    X = np.column_stack([np.ones(len(y)), x_theta, x_activity])
    if len(y) < 10 or np.linalg.matrix_rank(X) < 3:
        return np.nan
    return float(np.linalg.lstsq(X, y, rcond=None)[0][1])


def bootstrap_slope(df, theta_col, outcome, n_boot, rng):
    d = df[[theta_col, "log_n_interactions", outcome]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) < 20:
        return {"n_students": len(d), "beta_theta": np.nan, "ci_low": np.nan, "ci_high": np.nan}
    x = d[theta_col].to_numpy(float)
    a = d["log_n_interactions"].to_numpy(float)
    y = d[outcome].to_numpy(float)
    beta = ols_beta(x, a, y)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, len(d), len(d))
        boots[b] = ols_beta(x[idx], a[idx], y[idx])
    boots = boots[np.isfinite(boots)]
    if not len(boots):
        lo = hi = np.nan
    else:
        lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "n_students": int(len(d)), "beta_theta": beta,
        "ci_low": float(lo), "ci_high": float(hi),
        "bootstrap_valid": int(len(boots)),
        "ci_excludes_zero": bool(lo > 0 or hi < 0) if np.isfinite(lo + hi) else False,
    }


def _std(x):
    x = np.asarray(x, dtype=float)
    sd = x.std(ddof=0)
    return (x - x.mean()) / sd if sd > 0 else x * 0


def _winsorize(x, q=0.01):
    lo, hi = np.nanquantile(x, [q, 1 - q])
    return np.clip(x, lo, hi)


def primary_regressions(student_avg, n_boot, seed):
    """Pre-registered primary test plus labelled robustness checks.

    analysis = "primary": logloss_skill ~ z_early + z_log_n (the plan's test).
    Everything else is a robustness check and is labelled as such.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for (ds, model), sub in student_avg.groupby(["dataset", "model"], sort=True):
        sub = sub[sub.eligible_per_student].copy()
        if not len(sub):
            continue
        # Standardised within dataset, exactly as the plan states.
        sub["log_n_interactions"] = _std(np.log(sub.n_interactions.clip(lower=1)))
        sub["logloss_skill_winsor"] = _winsorize(sub["logloss_skill"].to_numpy(float))
        sub["z_theta_all"] = _std(sub.theta_all)
        if "theta_early_allrows" in sub and sub.theta_early_allrows.notna().all():
            sub["z_theta_early_allrows"] = _std(sub.theta_early_allrows)

        specs = [("primary", "z_early", "logloss_skill"),
                 ("secondary", "z_early", "brier_skill"),
                 ("robust_outlier_winsorized_1pct", "z_early", "logloss_skill_winsor"),
                 ("robust_difference_not_ratio", "z_early", "logloss_improvement"),
                 ("robust_symmetric_clipping", "z_early", "logloss_skill_symclip"),
                 ("sensitivity_theta_all_circular", "z_theta_all", "logloss_skill")]
        # Secondary (added before results were examined): ability-dependent calibration.
        specs += [("calibration", "z_early", "calibration_gap"),
                  ("calibration_theta_all", "z_theta_all", "calibration_gap")]
        if "z_theta_early_allrows" in sub:
            specs.append(("sensitivity_theta_with_scaffolding", "z_theta_early_allrows", "logloss_skill"))
            specs.append(("calibration_theta_with_scaffolding", "z_theta_early_allrows", "calibration_gap"))
        for analysis, ability, outcome in specs:
            result = bootstrap_slope(sub, ability, outcome, n_boot, rng)
            rows.append({"dataset": ds, "model": model, "analysis": analysis,
                         "ability_measure": ability, "outcome": outcome, **result})
    return pd.DataFrame(rows)


def add_reliability(regressions, students_by_ds):
    """theta reliability = 1 - mean(SE^2) / var(theta). Measurement error in theta
    shrinks the slope toward 0; beta / reliability is an approximate correction
    (exact only without covariates). Reported alongside, never instead."""
    rel = {}
    for ds, st in students_by_ds.items():
        if "theta_early_sd" in st:
            rel[ds] = float(1 - (st.theta_early_sd ** 2).mean() / st.theta_early.var())
    out = regressions.copy()
    out["theta_reliability"] = out.dataset.map(rel)
    early = out.ability_measure == "z_early"
    out["beta_disattenuated_approx"] = np.where(early, out.beta_theta / out.theta_reliability, np.nan)
    return out


def decision_rule(regressions):
    """Plan rule: a consistent trend = CI excludes 0 with the same sign in >= 2 of 3 datasets."""
    rows = []
    for (analysis, model), sub in regressions.groupby(["analysis", "model"], sort=True):
        pos = int(((sub.ci_low > 0)).sum())
        neg = int(((sub.ci_high < 0)).sum())
        rows.append({"analysis": analysis, "model": model,
                     "n_datasets": int(sub.dataset.nunique()),
                     "datasets_positive": pos, "datasets_negative": neg,
                     "consistent_trend": "positive" if pos >= 2 else "negative" if neg >= 2 else "none"})
    return pd.DataFrame(rows)


def skill_diagnostics(student_avg):
    """Is the per-student ratio dominated by a few extreme students?"""
    rows = []
    for (ds, model), sub in student_avg.groupby(["dataset", "model"], sort=True):
        d = sub[sub.eligible_per_student]
        s_ = d.logloss_skill
        q = s_.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
        extreme = s_ < -1          # model loss more than double the baseline
        rows.append({
            "dataset": ds, "model": model, "n_students": int(len(d)),
            "mean": float(s_.mean()), "median": float(s_.median()), "sd": float(s_.std()),
            **{f"q{int(k*100):02d}": float(v) for k, v in q.items()},
            "n_below_minus1": int(extreme.sum()),
            "pct_below_minus1": float(100 * extreme.mean()),
            "n_below_minus1_Q1": int((extreme & (d.quartile == 1)).sum()),
            "n_below_minus1_Q4": int((extreme & (d.quartile == 4)).sum()),
            "pct_baseline_clipped": float(100 * ((d.early_accuracy <= EPS_BASELINE) |
                                                 (d.early_accuracy >= 1 - EPS_BASELINE)).mean()),
        })
    return pd.DataFrame(rows)


def paired_beta_differences(student_avg, n_boot, seed, outcome="logloss_skill"):
    rng = np.random.default_rng(seed + 1)
    rows = []
    for ds in DATASETS:
        sub = student_avg[(student_avg.dataset == ds) & student_avg.eligible_per_student]
        wide = sub.pivot(index="user_id", columns="model", values=outcome)
        cov = sub.drop_duplicates("user_id").set_index("user_id")[["z_early", "n_interactions"]]
        common = wide.dropna().index.intersection(cov.dropna().index)
        if len(common) < 20:
            continue
        wide = wide.loc[common]
        cov = cov.loc[common]
        x = cov.z_early.to_numpy(float)
        log_n = np.log(cov.n_interactions.clip(lower=1).to_numpy(float))
        a = (log_n - log_n.mean()) / (log_n.std(ddof=0) or 1.0)
        models = [m for m in MODELS if m in wide.columns]
        for m1, m2 in itertools.combinations(models, 2):
            y1 = wide[m1].to_numpy(float)
            y2 = wide[m2].to_numpy(float)
            observed = ols_beta(x, a, y1) - ols_beta(x, a, y2)
            boots = np.empty(n_boot)
            for b in range(n_boot):
                idx = rng.integers(0, len(common), len(common))
                boots[b] = ols_beta(x[idx], a[idx], y1[idx]) - ols_beta(x[idx], a[idx], y2[idx])
            lo, hi = np.quantile(boots[np.isfinite(boots)], [0.025, 0.975])
            rows.append({
                "dataset": ds, "outcome": outcome,
                "model_1": m1, "model_2": m2,
                "beta_difference_model1_minus_model2": observed,
                "ci_low": float(lo), "ci_high": float(hi),
                "n_students": int(len(common)),
                "ci_excludes_zero": bool(lo > 0 or hi < 0),
            })
    return pd.DataFrame(rows)


def calibration_extremes(student_avg, threshold=0.10):
    """Share of students per quartile whose predictions are off by more than
    `threshold` on average (over- or under-predicting correctness)."""
    d = student_avg[student_avg.eligible_per_student]
    out = (d.assign(over=d.calibration_gap > threshold, under=d.calibration_gap < -threshold)
           .groupby(["dataset", "model", "quartile"])[["over", "under", "calibration_gap"]]
           .mean().reset_index()
           .rename(columns={"over": f"share_overpredicted_gt_{threshold}",
                            "under": f"share_underpredicted_gt_{threshold}",
                            "calibration_gap": "mean_calibration_gap"}))
    return out


def jt_statistic(values, groups):
    """Jonckheere statistic: count ordered cross-group pairs, ties count 0.5."""
    vals = np.asarray(values, dtype=float)
    grps = np.asarray(groups, dtype=int)
    levels = sorted(np.unique(grps))
    total = 0.0
    for i, gi in enumerate(levels):
        xi = vals[grps == gi]
        for gj in levels[i + 1:]:
            xj = np.sort(vals[grps == gj])
            left = np.searchsorted(xj, xi, side="left")
            right = np.searchsorted(xj, xi, side="right")
            total += np.sum((len(xj) - right) + 0.5 * (right - left))
    return float(total)


def jonckheere_permutation(student_avg, n_perm, seed):
    rng = np.random.default_rng(seed + 2)
    rows = []
    for (ds, model), sub in student_avg.groupby(["dataset", "model"], sort=True):
        d = sub[sub.eligible_per_student & sub.quartile.isin([1, 2, 3, 4])]
        d = d[["logloss_skill", "quartile"]].dropna()
        if len(d) < 20 or d.quartile.nunique() < 3:
            continue
        values = d.logloss_skill.to_numpy(float)
        labels = d.quartile.to_numpy(int)
        observed = jt_statistic(values, labels)
        perm = np.empty(n_perm)
        for b in range(n_perm):
            perm[b] = jt_statistic(values, rng.permutation(labels))
            
        levels = np.sort(np.unique(labels))

        expected = sum(
            np.sum(labels == levels[i]) *
            np.sum(labels == levels[j]) / 2.0
            for i in range(len(levels))
            for j in range(i + 1, len(levels))
        )
        p = (1 + np.sum(np.abs(perm - expected) >= abs(observed - expected))) / (n_perm + 1)
        rows.append({
            "dataset": ds, "model": model, "outcome": "logloss_skill",
            "jonckheere_statistic": observed, "permutation_p_two_sided": float(p),
            "n_students": int(len(d)), "n_permutations": int(n_perm),
            "direction": "increasing" if np.nanmedian(values[labels == 4]) >= np.nanmedian(values[labels == 1]) else "decreasing",
        })
    return pd.DataFrame(rows)


def group_bootstrap_ci(student_seed, merge_rules, n_boot, seed):
    """Student-bootstrap 95% CIs for group skill and calibration gap.

    Students are the sampling unit, so this is the right uncertainty for
    comparing ability groups, and it exists even when a model has one seed.
    Per-student loss sums are first averaged over seeds.
    """
    rng = np.random.default_rng(seed + 3)
    sums = ["model_ll_sum", "base_ll_sum", "prob_sum", "target_sum", "n_scored"]
    per = (student_seed.groupby(["dataset", "model", "user_id"], as_index=False)
           .agg(**{c: (c, "mean") for c in sums},
                quartile=("quartile", "first"), sd_group=("sd_group", "first")))
    rows = []
    for (ds, model), sub in per.groupby(["dataset", "model"], sort=True):
        sub = sub.copy()
        sub["sd_group_plot"] = sub["sd_group"].astype(int).replace(merge_rules.get(ds, {}))
        for group_type, col in (("quartile", "quartile"), ("sd_group", "sd_group_plot")):
            for group, g in sub.groupby(col, sort=True):
                a = g[sums].to_numpy(float)
                n = len(a)
                idx = rng.integers(0, n, (n_boot, n))
                tot = a[idx].sum(axis=1)                      # n_boot x 5
                skill_b = 1 - tot[:, 0] / tot[:, 1]
                cal_b = (tot[:, 2] - tot[:, 3]) / tot[:, 4]
                full = a.sum(axis=0)
                rows.append({
                    "dataset": ds, "model": model, "group_type": group_type, "group": int(group),
                    "n_students": n,
                    "pooled_logloss_skill": float(1 - full[0] / full[1]),
                    "skill_ci_low": float(np.quantile(skill_b, .025)),
                    "skill_ci_high": float(np.quantile(skill_b, .975)),
                    "calibration_gap": float((full[2] - full[3]) / full[4]),
                    "cal_ci_low": float(np.quantile(cal_b, .025)),
                    "cal_ci_high": float(np.quantile(cal_b, .975)),
                })
    return pd.DataFrame(rows)


def summarize_group_metrics(group_seed):
    keys = ["dataset", "model", "group_type", "group"]
    metrics = ["n_rows", "n_students", "auc", "ece_10",
               "mean_logloss_skill", "sd_logloss_skill", "mean_brier_skill",
               "median_logloss_skill", "pooled_logloss_skill",
               "mean_logloss_improvement", "calibration_gap"]
    out = group_seed.groupby(keys)[metrics].agg(["mean", "std"]).reset_index()
    out.columns = ["_".join([str(x) for x in c if x != ""]).rstrip("_")
                   if isinstance(c, tuple) else c for c in out.columns]
    return out


def plot_group_panels(group_seed, group_ci, outdir):
    for ds in DATASETS:
        for group_type in ("quartile", "sd_group"):
            d = group_seed[(group_seed.dataset == ds) & (group_seed.group_type == group_type)]
            if d.empty:
                continue
            order = [1, 2, 3, 4] if group_type == "quartile" else sorted(d.group.unique().tolist())
            if group_type == "quartile":
                labels = [f"Q{x}" for x in order]
            else:
                label_map = {
                    -4: "≤−1.5", -3: "−1.5 to −1.0", -2: "−1.0 to −0.5", -1: "−0.5 to 0",
                    1: "0 to 0.5", 2: "0.5 to 1.0", 3: "1.0 to 1.5", 4: "≥1.5"
                }
                if ds == "a09" and 4 not in order and 3 in order:
                    label_map[3] = "≥1.0"
                if ds == "a17" and -4 not in order and -3 in order:
                    label_map[-3] = "≤−1.0"
                labels = [label_map[x] for x in order]
            fig, axes = plt.subplots(1, 3, figsize=(18, 5))
            for model in MODELS:
                m = d[d.model == model]
                if m.empty:
                    continue
                summary = m.groupby("group").agg(
                    auc_mean=("auc", "mean"), auc_sd=("auc", "std"),
                ).reindex(order)
                ci = (group_ci[(group_ci.dataset == ds) & (group_ci.model == model) &
                               (group_ci.group_type == group_type)]
                      .set_index("group").reindex(order))
                x = np.arange(len(order))
                style = "--" if model.endswith("_ind") else "-"
                axes[0].errorbar(x, summary.auc_mean, yerr=summary.auc_sd.fillna(0), ls=style,
                                 marker="o", capsize=3, label=model.upper())
                axes[1].errorbar(x, ci.pooled_logloss_skill,
                                 yerr=[ci.pooled_logloss_skill - ci.skill_ci_low,
                                       ci.skill_ci_high - ci.pooled_logloss_skill],
                                 marker="o", capsize=3, ls=style, label=model.upper())
                axes[2].errorbar(x, ci.calibration_gap,
                                 yerr=[ci.calibration_gap - ci.cal_ci_low,
                                       ci.cal_ci_high - ci.calibration_gap],
                                 marker="o", capsize=3, ls=style, label=model.upper())
            axes[0].set_title("Pooled group AUC (bars: SD across seeds)")
            axes[0].set_ylabel("AUC")
            # No fixed 0-1 axis: it flattens real differences of 0.02-0.05.
            axes[1].set_title("Group log-loss skill (bars: 95% student bootstrap)")
            axes[1].set_ylabel("1 - sum model LL / sum baseline LL")
            axes[2].set_title("Calibration gap, predicted - actual (95% CI)")
            axes[2].set_ylabel("+ over-predicts correctness")
            axes[2].axhline(0, color="k", lw=0.8)
            for ax in axes:
                ax.set_xticks(np.arange(len(order)))
                ax.set_xticklabels(labels, rotation=25, ha="right")
                ax.set_xlabel("Ability group")
                ax.grid(alpha=0.25)
            axes[1].legend(title="Model")
            fig.suptitle(f"{ds.upper()} — {group_type.replace('_', ' ').title()}")
            fig.tight_layout()
            fig.savefig(outdir / f"{ds}_{group_type}_metrics.png", dpi=180, bbox_inches="tight")
            plt.close(fig)


def summarize_overall(overall_seed):
    numeric = [c for c in overall_seed.columns
               if c not in ("dataset", "model", "seed") and
               pd.api.types.is_numeric_dtype(overall_seed[c])]
    out = overall_seed.groupby(["dataset", "model"])[numeric].agg(["mean", "std"]).reset_index()
    out.columns = ["_".join([str(x) for x in c if x != ""]).rstrip("_")
                   if isinstance(c, tuple) else c for c in out.columns]
    return out


def extract_fit_metadata(root):
    rows = []
    metrics_dir = root / "results" / "phase5"
    all_json = sorted(metrics_dir.glob("metrics_*.json"))
    combined = [p for p in all_json if not re.search(r"_seed\d+\.json$", p.name)]
    for path in (combined or all_json):
        try:
            payload = json.loads(path.read_text())
        except Exception:
            continue
        if not isinstance(payload, list):
            continue
        for item in payload:
            fit = item.get("fit") or {}
            rows.append({
                "dataset": item.get("dataset"),
                "model": item.get("model"),
                "fold": item.get("fold"),
                "seed": item.get("seed"),
                "overall_auc_saved": item.get("auc"),
                "overall_brier_saved": item.get("brier"),
                "overall_accuracy_saved": item.get("accuracy"),
                "overall_log_loss_saved": item.get("log_loss"),
                "best_epoch": fit.get("best_epoch"),
                "best_val_loss": fit.get("best_val_loss"),
                "device": fit.get("device"),
                "architecture": fit.get("architecture"),
                "prediction_unit": fit.get("prediction_unit"),
            })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="Analyze saved Phase 5 predictions (no model retraining).")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                    help="performance-experiment directory; default is the package's parent")
    ap.add_argument("--bootstrap", type=int, default=2000,
                    help="Student bootstrap repetitions for primary regression CIs (default: 2000)")
    ap.add_argument("--group-bootstrap", type=int, default=1000,
                    help="Student bootstrap repetitions for group CIs in the plots (default: 1000)")
    ap.add_argument("--jt-permutations", type=int, default=1000,
                    help="Permutation repetitions for Jonckheere trend test (default: 1000)")
    ap.add_argument("--seed", type=int, default=20261210,
                    help="Random seed for bootstrap/permutation procedures")
    args = ap.parse_args()
    root = args.root.resolve()
    outdir = root / "results" / "phase5_analysis"
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Project root: {root}")
    print("Loading Phase 4 student metadata...")
    students = {ds: load_students(root, ds) for ds in DATASETS}
    print("Loading saved Phase 5 predictions...")
    pred = load_predictions(root)
    pred = attach_student_metadata(pred, students)

    # Every test student should occur in one fold per dataset/model/seed.
    for (ds, model, seed), sub in pred.groupby(["dataset", "model", "seed"]):
        counts = sub.groupby("user_id")["fold"].nunique()
        if (counts > 1).any():
            raise ValueError(f"{ds}/{model}/seed{seed}: some students appear in multiple test folds.")

    merges = load_merge_rules(root)
    audit = audit_runs(pred)
    overall_seed, student_seed, group_seed = summarize_seed_results(pred, merges)
    student_avg = (
        student_seed.groupby(["dataset", "model", "user_id"], as_index=False)
        .agg(
            theta_early=("theta_early", "first"),
            z_early=("z_early", "first"),
            theta_all=("theta_all", "first"),
            early_accuracy=("early_accuracy", "first"),
            n_interactions=("n_interactions", "first"),
            quartile=("quartile", "first"),
            sd_group=("sd_group", "first"),
            n_scored=("n_scored", "max"),
            logloss_skill=("logloss_skill", "mean"),
            brier_skill=("brier_skill", "mean"),
            model_log_loss=("model_log_loss", "mean"),
            baseline_log_loss=("baseline_log_loss", "mean"),
            model_brier=("model_brier", "mean"),
            baseline_brier=("baseline_brier", "mean"),
            logloss_improvement=("logloss_improvement", "mean"),
            logloss_skill_symclip=("logloss_skill_symclip", "mean"),
            calibration_gap=("calibration_gap", "mean"),
            n_seeds=("seed", "nunique"),
            **{c: (c, "first") for c in OPTIONAL_THETAS if c in student_seed.columns},
        )
    )
    student_avg["eligible_per_student"] = student_avg["n_scored"] >= 5

    print("Running student-level regressions and bootstrap confidence intervals...")
    regressions = primary_regressions(student_avg, args.bootstrap, args.seed)
    regressions = add_reliability(regressions, students)
    decisions = decision_rule(regressions)
    diagnostics = skill_diagnostics(student_avg)
    paired = pd.concat([paired_beta_differences(student_avg, args.bootstrap, args.seed),
                        paired_beta_differences(student_avg, args.bootstrap, args.seed,
                                                outcome="calibration_gap")], ignore_index=True)
    cal_extremes = calibration_extremes(student_avg)
    print("Running ordered-trend tests...")
    jt = jonckheere_permutation(student_avg, args.jt_permutations, args.seed)

    overall_summary = summarize_overall(overall_seed)
    group_summary = summarize_group_metrics(group_seed)
    print("Bootstrapping group confidence intervals...")
    group_ci = group_bootstrap_ci(student_seed, merges, args.group_bootstrap, args.seed)
    fit_meta = extract_fit_metadata(root)

    outputs = {
        "run_completeness_audit.csv": audit,
        "overall_metrics_by_seed.csv": overall_seed,
        "overall_metrics_summary.csv": overall_summary,
        "student_metrics_by_seed.csv": student_seed,
        "student_metrics_averaged_across_seeds.csv": student_avg,
        "ability_group_metrics_by_seed.csv": group_seed,
        "ability_group_metrics_summary.csv": group_summary,
        "ability_group_bootstrap_ci.csv": group_ci,
        "primary_regressions.csv": regressions,
        "decision_rule_summary.csv": decisions,
        "skill_score_diagnostics.csv": diagnostics,
        "calibration_extremes_by_quartile.csv": cal_extremes,
        "paired_model_slope_differences.csv": paired,
        "jonckheere_trend_tests.csv": jt,
        "training_fit_metadata.csv": fit_meta,
    }
    for filename, frame in outputs.items():
        frame.to_csv(outdir / filename, index=False)

    plot_group_panels(group_seed, group_ci, outdir)

    manifest = {
        "datasets": list(DATASETS),
        "models": list(MODELS),
        "prediction_files": [p.name for _, _, p in prediction_files(root)],
        "bootstrap_repetitions": args.bootstrap,
        "jonckheere_permutations": args.jt_permutations,
        "baseline": "Per-student early_accuracy, clipped to [0.01, 0.99]",
        "per_student_min_scored_rows": 5,
        "primary_regression": "logloss_skill ~ intercept + z_early + standardized log(total interactions)",
        "robustness_checks": ["brier_skill (secondary)", "1% winsorized skill",
                              "log-loss difference instead of ratio", "model probabilities clipped like the baseline",
                              "theta_all (circular)", "theta with scaffolding (A09/A17)"],
        "secondary_calibration_analysis": "calibration_gap (mean predicted - actual per student) ~ z_theta + standardized log(total interactions); "
                                          "also with theta_all and scaffolding-included theta; paired model differences; "
                                          "added to the analysis before results were examined, not in the original plan",
        "group_plot_skill": "pooled ratio-of-sums skill per group (robust to near-zero baselines)",
        "group_plot_error_bars": "AUC: SD across seeds; skill and calibration: 95% student bootstrap CI (seed-averaged)",
        "group_bootstrap_repetitions": args.group_bootstrap,
        "primary_outcome": "logloss_skill = 1 - model mean log loss / baseline mean log loss",
        "secondary_outcome": "brier_skill = 1 - model mean Brier / baseline mean Brier",
        "sd_group_merges": {ds: {str(k): int(v) for k, v in mp.items()} for ds, mp in merges.items()},
        "notes": [
            "All evaluation metrics are recomputed from saved scored-row predictions.",
            "Student-level skill scores are computed separately for each seed, then averaged across seeds before regression.",
            "Pooled AUC and ECE are computed from scored interactions within each ability group.",
            "No theta, ability group, MCAS, or student metadata is passed into model predictions.",
            "The pipeline does not retrain models or modify original prediction files.",
            "The default SD-band merge map follows the pre-registered plan when no Phase 4 group_merges.csv is present."
        ]
    }
    (outdir / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2))

    print("\nAnalysis complete.")
    print(f"Outputs: {outdir}")
    print("\nRun completeness:")
    print(audit[["dataset", "model", "n_folds_present", "n_seeds_present",
                 "complete_5_folds_for_each_seed"]].to_string(index=False))
    if (audit["n_folds_present"] < 5).any():
        print("\nWARNING: At least one dataset/model is missing one or more folds.")
    print("\nPrimary regression results:")
    if not regressions.empty:
        print(regressions[regressions.analysis == "primary"][
            ["dataset", "model", "beta_theta", "ci_low", "ci_high",
             "beta_disattenuated_approx", "n_students"]
        ].to_string(index=False))
        print("\nDecision rule (CI excludes 0, same sign, >= 2 of 3 datasets):")
        print(decisions[decisions.analysis.isin(["primary", "robust_difference_not_ratio",
                                                 "robust_outlier_winsorized_1pct"])]
              .to_string(index=False))
        print("\nCalibration slope (change in predicted - actual per +1 SD of ability):")
        print(regressions[regressions.analysis == "calibration"][
            ["dataset", "model", "beta_theta", "ci_low", "ci_high", "n_students"]].to_string(index=False))
        print("\nDecision rule for calibration:")
        print(decisions[decisions.analysis.str.startswith("calibration")].to_string(index=False))
        print("\nSkill-score outliers (students with skill < -1):")
        print(diagnostics[["dataset", "model", "median", "mean", "pct_below_minus1",
                           "n_below_minus1_Q1", "n_below_minus1_Q4"]].to_string(index=False))
    if (audit["n_seeds_present"] < 2).any():
        print("\nNOTE: some models have only 1 seed, so seed SDs and error bars are empty.")


if __name__ == "__main__":
    main()