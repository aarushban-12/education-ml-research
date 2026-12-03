"""Phase 4 tests. Run from performance-experiment/:  pytest tests/test_enrichment.py -v
Each test runs on every dataset whose frozen files exist.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config as C  # noqa: E402
from enrich import sha256  # noqa: E402

READY = [d for d in C.DATASETS if (C.OUT_DIR / f"{d}_interactions.parquet").exists()]
pytestmark = pytest.mark.skipif(not READY, reason="run src/enrich.py first")


@pytest.fixture(scope="module", params=READY)
def data(request):
    ds = request.param
    return (ds,
            pd.read_parquet(C.OUT_DIR / f"{ds}_interactions.parquet"),
            pd.read_parquet(C.OUT_DIR / f"{ds}_students.parquet"))


def test_1_checksums_match(data):
    ds, _, _ = data
    text = C.DATA_MD.read_text()
    for name in (f"{ds}_interactions.parquet", f"{ds}_students.parquet"):
        m = re.search(rf"`{re.escape(name)}`: `([0-9a-f]{{64}})`", text)
        assert m, f"{name} missing from DATA.md"
        assert m.group(1) == sha256(C.OUT_DIR / name), f"{name} changed after freezing"


def test_2_positions(data):
    _, d, _ = data
    assert not d.duplicated(["user_id", "position"]).any()
    assert (d.groupby("user_id")["position"].agg(lambda x: list(x) == list(range(len(x))))).all()


def test_3_windows(data):
    _, d, _ = data
    assert (d["in_early_window"] ^ d["is_eval_target"]).all()
    g = d.groupby("user_id")
    assert (g.apply(lambda x: x.loc[x.in_early_window, "is_first_encounter"].sum())
            >= C.MIN_FIRST_ENCOUNTERS).all()
    assert (g["is_eval_target"].sum() >= C.MIN_EVAL_ROWS).all()
    assert (~d["is_scored"] | (d["is_eval_target"] & d["is_original"])).all()
    assert d["is_scored"].any()
    # early window is a prefix: no early row after an eval row
    assert (g["in_early_window"].apply(lambda x: x.is_monotonic_decreasing)).all()


def test_4_counts_match_slow_loop(data):
    ds, d, _ = data
    q, sk = C.DATASETS[ds]["question_col"], C.DATASETS[ds]["skill_col"]
    rng = np.random.default_rng(0)
    users = rng.choice(d["user_id"].unique(), size=min(200, d["user_id"].nunique()), replace=False)
    for u in users:
        x = d[d["user_id"] == u].sort_values("position")
        seen_q, att, cor = set(), {}, {}
        for r in x.itertuples(index=False):
            r = r._asdict()
            s = r[sk]
            assert r["is_first_encounter"] == (r[q] not in seen_q)
            assert r["prior_attempts_skill"] == att.get(s, 0)
            assert r["prior_correct_skill"] == cor.get(s, 0)
            assert r["prior_incorrect_skill"] == att.get(s, 0) - cor.get(s, 0)
            seen_q.add(r[q]); att[s] = att.get(s, 0) + 1; cor[s] = cor.get(s, 0) + r["correct"]


def test_5_quartiles_balanced(data):
    _, _, s = data
    n = s["quartile"].value_counts()
    assert set(n.index) == {1, 2, 3, 4} and n.max() - n.min() <= 1
    assert (s.groupby("quartile")["theta_early"].max().diff().dropna() > 0).all()


def test_6_sd_groups(data):
    _, _, s = data
    assert set(s["sd_group"]) <= {-4, -3, -2, -1, 1, 2, 3, 4}
    k = np.clip(np.floor(s["z_early"] / C.SD_STEP), -4, 3).astype(int)
    assert (s["sd_group"] == np.where(k >= 0, k + 1, k)).all()


def test_7_z_standardised(data):
    _, _, s = data
    assert abs(s["z_early"].mean()) < 1e-6
    assert abs(s["z_early"].std(ddof=0) - 1) < 1e-6


def test_8_folds(data):
    _, _, s = data
    assert set(s["fold"]) == set(range(C.N_FOLDS))
    assert set(s["val_bucket"]) == set(range(C.N_VAL_BUCKETS))
    share = pd.crosstab(s["fold"], s["quartile"], normalize="columns")
    assert (share.sub(1 / C.N_FOLDS).abs() < 0.02).all().all()


def test_9_no_leaks_no_gaps(data):
    _, d, s = data
    assert not set(C.LEAKY_COLS) & set(d.columns), "answer-revealing columns present"
    assert "MCAS" not in d.columns and "mcas_quartile" not in d.columns
    assert d.notna().all().all()
    per_user = ["theta_early", "quartile", "sd_group", "fold", "val_bucket"]
    assert (d.groupby("user_id")[per_user].nunique() == 1).all().all()
    assert set(d["user_id"]) == set(s["user_id"])


def test_10_irt_stable(data):
    ds, _, _ = data
    for tag in ("early", "all"):
        stab = pd.read_csv(C.RESULTS_DIR / f"irt_seed_stability_{ds}_{tag}.csv")
        assert (stab["pearson_r"] > C.IRT_SEED_CORR_MIN).all()
