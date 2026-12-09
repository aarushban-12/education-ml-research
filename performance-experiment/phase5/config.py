from pathlib import Path

# This folder is intended to be copied into performance-experiment/.
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "enriched"
RESULTS_DIR = ROOT / "results" / "phase5"
DATASETS = ("a09", "a17", "junyi")
ID_COL = "user_id"
ORDER_COL = "position"
SKILL_COLS = {"a09": "skill_combination_id", "a17": "skill_id", "junyi": "skill_id"}
TARGET_COL = "correct"
SCORED_COL = "is_scored"
FOLD_COL = "fold"
VAL_BUCKET_COL = "val_bucket"

# A fixed, explicit validation bucket within the non-test students.
VALIDATION_BUCKET = 0
SEED = 2026

# Neural model defaults; keep these fixed across datasets unless a documented
# validation-only hyperparameter experiment is deliberately performed.
EMBED_DIM = 64
HIDDEN_DIM = 64
DROPOUT = 0.20
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
MAX_EPOCHS = 100
PATIENCE = 7
MAX_CONTEXT = 200  # SAKT context window; DKT retains the full student history.
BATCH_SIZE = 64
