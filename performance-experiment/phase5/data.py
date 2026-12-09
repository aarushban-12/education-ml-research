from __future__ import annotations
import numpy as np
import pandas as pd
from . import config as C

REQUIRED = {C.ID_COL, C.ORDER_COL, C.TARGET_COL, C.SCORED_COL, C.FOLD_COL,
            C.VAL_BUCKET_COL, "prior_correct_skill", "prior_incorrect_skill"}


def load_dataset(dataset: str):
    if dataset not in C.DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}; choose from {C.DATASETS}")
    ip = C.DATA_DIR / f"{dataset}_interactions.parquet"
    sp = C.DATA_DIR / f"{dataset}_students.parquet"
    if not ip.exists() or not sp.exists():
        raise FileNotFoundError(
            f"Missing frozen Phase 4 files. Expected:\n  {ip}\n  {sp}\n"
            "Run the Phase 4 enrichment pipeline first."
        )
    interactions = pd.read_parquet(ip)
    students = pd.read_parquet(sp)
    skill_col = C.SKILL_COLS[dataset]
    needed = REQUIRED | {skill_col}
    missing = needed - set(interactions.columns)
    if missing:
        raise ValueError(f"{dataset}: interaction parquet is missing columns: {sorted(missing)}")
    if interactions[list(REQUIRED)].isna().any().any():
        raise ValueError("Required Phase 5 columns contain missing values")
    if interactions.duplicated([C.ID_COL, C.ORDER_COL]).any():
        raise ValueError("Duplicate (user_id, position) rows found")
    # A09 is already position-ordered; A17 is position-ordered after enrichment;
    # Junyi's position is the saved continuity order. Never re-sort Junyi by time.
    interactions = interactions.sort_values([C.ID_COL, C.ORDER_COL], kind="mergesort").reset_index(drop=True)
    interactions[C.TARGET_COL] = interactions[C.TARGET_COL].astype(int)
    interactions[C.SCORED_COL] = interactions[C.SCORED_COL].astype(bool)
    interactions[skill_col] = interactions[skill_col].astype(str)
    if not interactions[C.TARGET_COL].isin([0, 1]).all():
        raise ValueError("correct must be binary 0/1")
    # Every student must have one frozen fold and validation bucket.
    chk = interactions.groupby(C.ID_COL)[[C.FOLD_COL, C.VAL_BUCKET_COL]].nunique()
    if (chk > 1).any().any():
        raise ValueError("Fold/validation assignments vary within a student")
    return interactions, students, skill_col


def split_students(df: pd.DataFrame, fold: int):
    st = df[[C.ID_COL, C.FOLD_COL, C.VAL_BUCKET_COL]].drop_duplicates()
    if fold not in set(st[C.FOLD_COL].astype(int)):
        raise ValueError(f"Fold {fold} is not present")
    test_ids = set(st.loc[st[C.FOLD_COL] == fold, C.ID_COL])
    remaining = st.loc[st[C.FOLD_COL] != fold]
    val_ids = set(remaining.loc[remaining[C.VAL_BUCKET_COL] == C.VALIDATION_BUCKET, C.ID_COL])
    train_ids = set(remaining.loc[remaining[C.VAL_BUCKET_COL] != C.VALIDATION_BUCKET, C.ID_COL])
    if not train_ids or not val_ids or not test_ids:
        raise ValueError("Train/validation/test split is empty; check fold and val_bucket columns")
    return train_ids, val_ids, test_ids


def student_groups(df: pd.DataFrame, ids, skill_col):
    sub = df[df[C.ID_COL].isin(ids)]
    return [(sid, g.sort_values(C.ORDER_COL, kind="mergesort").reset_index(drop=True))
            for sid, g in sub.groupby(C.ID_COL, sort=False)]


def skill_mapping(df: pd.DataFrame):
    # Mapping is fit on the training fold only. Unknown skills at inference map to 0.
    vals = sorted(df.unique().tolist())
    return {s: i + 1 for i, s in enumerate(vals)}


def encode_skills(df, skill_col, mapping):
    return df[skill_col].astype(str).map(mapping).fillna(0).astype(int).to_numpy()
