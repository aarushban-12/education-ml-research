import numpy as np
import pandas as pd
import pytest
import torch

from phase5 import config as C
from phase5.data import (
    split_students,
    student_groups,
    skill_mapping,
    encode_skills,
    load_dataset,
)
from phase5.neural import DKT, SAKT


# ============================================================
# Helpers
# ============================================================

def make_dkt():
    return DKT(10, hidden=8, dropout=0).eval()


def make_sakt(max_len=10):
    return SAKT(
        10,
        emb=8,
        heads=2,
        dropout=0,
        max_len=max_len
    ).eval()


def assert_prefix_invariance(model, skills, responses, prefix_len):
    """
    Predictions within a prefix must not depend on future interactions.
    """
    model.eval()

    with torch.no_grad():
        full_output = model(skills, responses)

        prefix_output = model(
            skills[:, :prefix_len],
            responses[:, :prefix_len]
        )

    assert torch.allclose(
        full_output[:, :prefix_len],
        prefix_output,
        atol=1e-6,
        rtol=1e-6
    )


def make_interactions():
    return pd.DataFrame({
        C.ID_COL: [2, 1, 2, 1],
        C.ORDER_COL: [1, 1, 0, 0],
        C.TARGET_COL: [1, 0, 0, 1],
        C.SCORED_COL: [True, True, True, True],
        C.FOLD_COL: [0, 1, 0, 1],
        C.VAL_BUCKET_COL: [1, 0, 1, 0],
        "prior_correct_skill": [0, 0, 1, 0],
        "prior_incorrect_skill": [0, 0, 0, 0],
        "skill": ["b", "b", "a", "a"],
    })


def prepare_load_dataset(monkeypatch, tmp_path, interactions):
    """
    Set up load_dataset without requiring actual parquet files.
    """
    monkeypatch.setattr(C, "DATA_DIR", tmp_path)
    monkeypatch.setattr(C, "DATASETS", ("test",))
    monkeypatch.setattr(C, "SKILL_COLS", {"test": "skill"})

    interaction_path = tmp_path / "test_interactions.parquet"
    student_path = tmp_path / "test_students.parquet"

    interaction_path.touch()
    student_path.touch()

    def fake_read_parquet(path):
        if str(path).endswith("_interactions.parquet"):
            return interactions.copy()
        return pd.DataFrame()

    monkeypatch.setattr(pd, "read_parquet", fake_read_parquet)


# ============================================================
# Student split tests
# ============================================================

def test_split_is_student_disjoint():
    df = pd.DataFrame({
        C.ID_COL: range(12),
        C.FOLD_COL: [i % 3 for i in range(12)],
        C.VAL_BUCKET_COL: [i % 2 for i in range(12)]
    })

    tr, va, te = split_students(df, 0)

    assert not (tr & va)
    assert not (tr & te)
    assert not (va & te)

    assert tr | va | te == set(range(12))

    assert tr
    assert va
    assert te


def test_split_rejects_missing_fold():
    df = pd.DataFrame({
        C.ID_COL: range(6),
        C.FOLD_COL: [0, 1, 0, 1, 0, 1],
        C.VAL_BUCKET_COL: [0, 1, 0, 1, 0, 1]
    })

    with pytest.raises(ValueError, match="not present"):
        split_students(df, 5)


# ============================================================
# DKT tests
# ============================================================

def test_dkt_output_shape():
    model = make_dkt()

    skills = torch.tensor([[1, 2, 3]])
    responses = torch.tensor([[0, 1, 0]])

    output = model(skills, responses)

    assert output.shape == (1, 3)


def test_dkt_batch_output_shape():
    model = make_dkt()

    skills = torch.tensor([
        [1, 2, 3, 4],
        [2, 3, 4, 5]
    ])

    responses = torch.tensor([
        [0, 1, 0, 1],
        [1, 0, 1, 0]
    ])

    output = model(skills, responses)

    assert output.shape == (2, 4)
    assert torch.isfinite(output).all()


def test_dkt_uses_joint_one_hot_input():
    model = make_dkt()

    assert model.lstm.input_size == 2 * model.n_items
    assert model.output.out_features == model.n_items

    # DKT uses one-hot interaction encoding, not an embedding layer.
    assert not hasattr(model, "interaction")


def test_dkt_dropout_configuration():
    model = DKT(10, hidden=64, dropout=0.2)

    assert model.dropout.p == pytest.approx(0.2)


def test_dkt_current_prediction_does_not_use_current_response():
    model = make_dkt()

    skills = torch.tensor([[1, 2, 3]])

    r1 = torch.tensor([[0, 1, 0]])
    r2 = torch.tensor([[0, 1, 1]])

    with torch.no_grad():
        p1 = model(skills, r1)
        p2 = model(skills, r2)

    assert torch.allclose(p1[:, 2], p2[:, 2])


def test_dkt_predictions_are_independent_of_future_interactions():
    torch.manual_seed(3)

    model = make_dkt()

    skills = torch.tensor([[1, 2, 3, 4, 5]])
    responses = torch.tensor([[0, 1, 0, 1, 0]])

    assert_prefix_invariance(
        model,
        skills,
        responses,
        prefix_len=3
    )


# ============================================================
# SAKT tests
# ============================================================

def test_sakt_output_shape():
    model = make_sakt()

    skills = torch.tensor([[1, 2, 3]])
    responses = torch.tensor([[0, 1, 0]])

    output = model(skills, responses)

    assert output.shape == (1, 3)


def test_sakt_batch_output_shape():
    model = make_sakt()

    skills = torch.tensor([
        [1, 2, 3, 4],
        [2, 3, 4, 5]
    ])

    responses = torch.tensor([
        [0, 1, 0, 1],
        [1, 0, 1, 0]
    ])

    output = model(skills, responses)

    assert output.shape == (2, 4)
    assert torch.isfinite(output).all()


def test_sakt_current_prediction_does_not_use_current_response():
    model = make_sakt()

    skills = torch.tensor([[1, 2, 3]])

    r1 = torch.tensor([[0, 1, 0]])
    r2 = torch.tensor([[0, 1, 1]])

    with torch.no_grad():
        p1 = model(skills, r1)
        p2 = model(skills, r2)

    assert torch.allclose(p1[:, 2], p2[:, 2])


def test_sakt_predictions_are_independent_of_future_interactions():
    torch.manual_seed(4)

    model = make_sakt()

    skills = torch.tensor([[1, 2, 3, 4, 5]])
    responses = torch.tensor([[0, 1, 0, 1, 0]])

    assert_prefix_invariance(
        model,
        skills,
        responses,
        prefix_len=3
    )


def test_sakt_rejects_sequences_above_max_length():
    model = make_sakt(max_len=3)

    skills = torch.tensor([[1, 2, 3, 4]])
    responses = torch.tensor([[0, 1, 0, 1]])

    with pytest.raises(ValueError, match="max_len"):
        model(skills, responses)


def test_sakt_rejects_invalid_embedding_configuration():
    with pytest.raises(ValueError, match="divisible"):
        SAKT(10, emb=10, heads=3)


# ============================================================
# Data utility tests
# ============================================================

def test_student_groups_preserve_chronological_order():
    df = pd.DataFrame({
        C.ID_COL: [1, 1, 1, 2],
        C.ORDER_COL: [3, 1, 2, 1],
        "skill": ["c", "a", "b", "d"]
    })

    groups = student_groups(df, {1}, "skill")

    assert len(groups) == 1

    student_id, group = groups[0]

    assert student_id == 1
    assert group[C.ORDER_COL].tolist() == [1, 2, 3]
    assert group["skill"].tolist() == ["a", "b", "c"]


def test_skill_mapping_is_deterministic():
    skills = pd.Series(["c", "a", "b", "a"])

    mapping = skill_mapping(skills)

    assert mapping == {
        "a": 1,
        "b": 2,
        "c": 3
    }


def test_unknown_skills_map_to_zero():
    mapping = {
        "a": 1,
        "b": 2
    }

    df = pd.DataFrame({
        "skill": ["a", "b", "unknown"]
    })

    encoded = encode_skills(df, "skill", mapping)

    assert encoded.tolist() == [1, 2, 0]


# ============================================================
# Dataset loading tests
# ============================================================

def test_load_dataset_sorts_chronologically(monkeypatch, tmp_path):
    interactions = make_interactions()

    prepare_load_dataset(
        monkeypatch,
        tmp_path,
        interactions
    )

    loaded, students, skill_col = load_dataset("test")

    assert skill_col == "skill"

    assert loaded[C.ID_COL].tolist() == [1, 1, 2, 2]
    assert loaded[C.ORDER_COL].tolist() == [0, 1, 0, 1]


def test_load_dataset_rejects_duplicate_positions(monkeypatch, tmp_path):
    interactions = make_interactions()

    interactions = pd.concat(
        [interactions, interactions.iloc[[0]]],
        ignore_index=True
    )

    prepare_load_dataset(
        monkeypatch,
        tmp_path,
        interactions
    )

    with pytest.raises(ValueError, match="Duplicate"):
        load_dataset("test")


def test_load_dataset_rejects_nonbinary_targets(monkeypatch, tmp_path):
    interactions = make_interactions()
    interactions.loc[0, C.TARGET_COL] = 2

    prepare_load_dataset(
        monkeypatch,
        tmp_path,
        interactions
    )

    with pytest.raises(ValueError, match="binary"):
        load_dataset("test")


def test_load_dataset_rejects_inconsistent_student_folds(monkeypatch, tmp_path):
    interactions = make_interactions()

    # Give the same student two different fold assignments.
    interactions.loc[0, C.FOLD_COL] = 2

    prepare_load_dataset(
        monkeypatch,
        tmp_path,
        interactions
    )

    with pytest.raises(ValueError, match="assignments vary"):
        load_dataset("test")


def test_load_dataset_rejects_missing_required_columns(monkeypatch, tmp_path):
    interactions = make_interactions().drop(
        columns=["prior_correct_skill"]
    )

    prepare_load_dataset(
        monkeypatch,
        tmp_path,
        interactions
    )

    with pytest.raises(ValueError, match="missing columns"):
        load_dataset("test")


# ============================================================
# Classical models, individualization, and the calibration metric
# ============================================================
import sys
from pathlib import Path

from phase5.bkt import fit_bkt
from phase5.individualized import early_ability, prior_classes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase5_analysis"))
import analyze_phase5 as AN  # noqa: E402


def test_bkt_recovers_known_parameters():
    """BKT fitted on data simulated from known parameters gets them back."""
    rng = np.random.default_rng(0)
    true = dict(p0=0.30, learn=0.15, guess=0.20, slip=0.10)
    rows = []
    for u in range(600):
        known = rng.random() < true["p0"]
        for t in range(20):
            p = (1 - true["slip"]) if known else true["guess"]
            rows.append((u, "s1", int(rng.random() < p), True))
            if not known and rng.random() < true["learn"]:
                known = True
    df = pd.DataFrame(rows, columns=["user_id", "skill", "correct", "is_scored"])
    model = fit_bkt(df.groupby("user_id", sort=False), "skill")
    p0, learn, guess, slip = model["params"]["s1"]
    assert abs(p0 - true["p0"]) < 0.07
    assert abs(learn - true["learn"]) < 0.05
    assert abs(guess - true["guess"]) < 0.05
    assert abs(slip - true["slip"]) < 0.05


def test_calibration_gap_sign():
    """Over-prediction gives a positive gap, under-prediction a negative one."""
    n = 10
    frame = pd.DataFrame({
        "user_id": [1] * n + [2] * n,
        "dataset": "toy", "model": "toy", "fold": 0, "seed": 0,
        "position": list(range(n)) * 2,
        # Student 1: model says 0.9, student gets half right  -> over-predicts.
        # Student 2: model says 0.2, student gets all right   -> under-predicts.
        "probability": [0.9] * n + [0.2] * n,
        "target": [1, 0] * (n // 2) + [1] * n,
        "early_accuracy": 0.5,
        "theta_early": 0.0, "z_early": 0.0, "theta_all": 0.0,
        "n_interactions": 2 * n, "quartile": 1, "sd_group": 1,
    })
    out = AN.student_scores(frame).set_index("user_id")
    assert out.loc[1, "calibration_gap"] == pytest.approx(0.9 - 0.5)
    assert out.loc[2, "calibration_gap"] == pytest.approx(0.2 - 1.0)


def _early_frame(test_correct):
    """Ten training students (half right) and ten test students (all right or all wrong)."""
    rows = []
    for u in range(10):
        rows += [(u, c, True) for c in [1, 0] * 5]
    for u in range(10, 20):
        rows += [(u, test_correct, True)] * 10
    return pd.DataFrame(rows, columns=["user_id", "correct", "in_early_window"])


def test_individualized_ability_uses_training_students_only():
    """Changing test students' answers must not move the training mean, the training
    students' ability values, or the BKT-IND class cut points."""
    train_ids = list(range(10))
    a_hi, default_hi = early_ability(_early_frame(1), train_ids)
    a_lo, default_lo = early_ability(_early_frame(0), train_ids)

    assert default_hi == pytest.approx(default_lo)
    for u in train_ids:
        assert a_hi[u] == pytest.approx(a_lo[u])
    # Test students' own values do differ (their own early answers are used).
    assert a_hi[15] > a_lo[15]

    _, cuts_hi = prior_classes(a_hi, train_ids, default_hi)
    _, cuts_lo = prior_classes(a_lo, train_ids, default_lo)
    assert np.allclose(cuts_hi, cuts_lo)


def test_bkt_predictions_stay_valid_on_long_sequences():
    """Parameters that let rounding drift push knowledge past 1 (found in A09) must
    still give probabilities in [0, 1] over a very long sequence."""
    from phase5.bkt import predict_bkt
    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame({"user_id": 1, "skill": "s", "position": range(n),
                       "correct": rng.integers(0, 2, n), "is_scored": True})
    model = {"params": {"s": np.array([0.001, 0.001, 0.1418124499399516, 0.1418124499399516])},
             "pooled": np.array([0.2, 0.1, 0.2, 0.1])}
    p = np.array([r[-1] for r in predict_bkt(model, df.groupby("user_id"), "skill")])
    assert np.all((p >= 0) & (p <= 1))