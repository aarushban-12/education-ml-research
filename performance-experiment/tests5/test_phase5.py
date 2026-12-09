import numpy as np
import pandas as pd
from phase5.data import split_students
from phase5.neural import DKT, SAKT
import torch


def test_split_is_student_disjoint():
    df = pd.DataFrame({"user_id": range(20), "fold": [i % 5 for i in range(20)],
                       "val_bucket": [i % 2 for i in range(20)]})
    tr, va, te = split_students(df, 0)
    assert not (tr & va or tr & te or va & te)
    assert tr | va | te == set(range(20))


def test_dkt_output_shape():
    m = DKT(10, emb=8, hidden=8, dropout=0)
    s = torch.tensor([[1, 2, 3]])
    r = torch.tensor([[0, 1, 0]])
    assert m(s, r).shape == (1, 3)


def test_sakt_output_shape():
    m = SAKT(10, emb=8, heads=2, dropout=0, max_len=10)
    s = torch.tensor([[1, 2, 3]])
    r = torch.tensor([[0, 1, 0]])
    assert m(s, r).shape == (1, 3)


def test_dkt_current_prediction_does_not_use_current_response():
    torch.manual_seed(3)
    m = DKT(10, emb=8, hidden=8, dropout=0).eval()
    skills = torch.tensor([[1, 2, 3]])
    r1 = torch.tensor([[0, 1, 0]])
    r2 = torch.tensor([[0, 1, 1]])
    # Changing the final response cannot change the prediction for that same row.
    assert torch.allclose(m(skills, r1)[:, 2], m(skills, r2)[:, 2])


def test_sakt_current_prediction_does_not_use_current_response():
    torch.manual_seed(4)
    m = SAKT(10, emb=8, heads=2, dropout=0, max_len=10).eval()
    skills = torch.tensor([[1, 2, 3]])
    r1 = torch.tensor([[0, 1, 0]])
    r2 = torch.tensor([[0, 1, 1]])
    assert torch.allclose(m(skills, r1)[:, 2], m(skills, r2)[:, 2])
