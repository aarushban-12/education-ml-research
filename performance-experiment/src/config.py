"""Phase 4 settings. Change values here, never inside enrich.py / fit_irt.py.

Paths are relative to performance-experiment/. Run everything from that folder:
    cd performance-experiment
    python src/enrich.py --dataset all
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # performance-experiment/
OUT_DIR = ROOT / "enriched"                         # frozen parquet files (gitignored)
RESULTS_DIR = ROOT / "results"                      # small CSV/JSON/PNG outputs (commit these)
DATA_MD = ROOT / "DATA.md"                          # checksums are written here

# ---------------------------------------------------------------------------
# Datasets. `order` says how position is built:
#   "position"  -> file already has a correct 0..n-1 position column (A09)
#   "sort"      -> stable sort by sort_cols (A17)
#   "file"      -> keep the row order exactly as saved (Junyi: continuity order).
#                  NEVER re-sort Junyi; the order is the reconstruction.
# ---------------------------------------------------------------------------
DATASETS = {
    "a09": {
        "filtered": ROOT / "assistments2009/assistments2009_filtered.parquet",
        "unfiltered": ROOT / "assistments2009/assistments2009_cleaned_all_students.parquet",
        "question_col": "problem_id",
        "skill_col": "skill_combination_id",
        "order": "position",
        "sort_cols": None,
        "mcas": None,
        "irt_filter": "original == 1",      # main questions only (scaffolding excluded)
    },
    "a17": {
        "filtered": ROOT / "assistments2017/assistments2017_filtered.parquet",
        "unfiltered": ROOT / "assistments2017/assistments2017_cleaned.parquet",
        "question_col": "question_id",
        "skill_col": "skill_id",
        "order": "sort",
        "sort_cols": ["timestamp", "action_num"],
        "mcas": ROOT / "assistments2017/assistments2017_student_mcas.parquet",
        "irt_filter": "scaffold == 0",      # main questions only (scaffolding excluded)
    },
    "junyi": {
        # Models run on the 25k-student subsample (after filtering ~16.8k).
        # Switch to junyi_filtered.parquet / junyi_unfiltered.parquet for the full set.
        "filtered": ROOT / "junyi/junyi_filtered_subsample.parquet",
        "unfiltered": ROOT / "junyi/junyi_unfiltered_subsample.parquet",
        "question_col": "question_id",
        "skill_col": "skill_id",
        "order": "file",
        "sort_cols": None,
        "mcas": None,
    },
}

# "irt_filter" (optional, per dataset): pandas query selecting the rows that are
# real items. Scaffolding questions depend on the main question, which breaks
# IRT's local-independence assumption, so they are left out of IRT.
# They stay in the sequences as model input.
# Datasets without the key (Junyi) treat every row as an item.

# Columns that reveal the answer. Kept for description only; enrich.py drops
# them from the frozen interaction file so no model can use them.
LEAKY_COLS = ["attempt_count", "hint_count", "attemptCount", "hintCount",
              "total_attempt_cnt", "used_hint_cnt"]

# 4.2 early window (must match the cleaning notebooks)
EARLY_FRACTION = 0.40
MIN_FIRST_ENCOUNTERS = 20
MIN_EVAL_ROWS = 5

# 4.3 IRT
IRT_SEEDS = [0, 1, 2]
IRT_LR = 0.1                 # py-irt 0.1.1 default start
IRT_LR_DECAY = 0.998         # lr x0.998 per epoch (0.1 -> ~0.002 by epoch 2000)
IRT_MIN_EPOCHS = 2000
IRT_MAX_EPOCHS = 5000
IRT_WINDOW = 50              # rolling-average window
IRT_TOL = 0.001              # stop when rolling mean of nll changes < 0.1 %
IRT_SEED_CORR_MIN = 0.99

# 4.7 / 4.9 SD groups
SD_STEP = 0.5
MIN_OUTER_GROUP = 100        # outer group smaller than this -> merged at analysis time

# 4.10 folds
N_FOLDS = 5
N_VAL_BUCKETS = 10
FOLD_SEED = 2026
VAL_SEED = 2027

# A17 MCAS: values below this are treated as missing (dataset uses a sentinel, e.g. -999)
MCAS_MIN_VALID = 0
