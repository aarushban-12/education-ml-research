import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression


def fit_pfa(train_df, skill_col):
    # PFA uses the strictly-prior counts generated in Phase 4. These counts
    # include all prior sequence interactions, including scaffolding/early rows.
    train = train_df.loc[train_df.is_scored].copy()
    if train.empty:
        raise ValueError("No scored training rows for PFA")
    X = train[[skill_col, "prior_correct_skill", "prior_incorrect_skill"]].copy()
    X[skill_col] = X[skill_col].astype(str)
    y = train.correct.astype(int)
    prep = ColumnTransformer([
        ("skill", OneHotEncoder(handle_unknown="ignore"), [skill_col]),
        ("counts", StandardScaler(), ["prior_correct_skill", "prior_incorrect_skill"]),
    ])
    model = Pipeline([("features", prep),
                      ("lr", LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs"))])
    model.fit(X, y)
    return model


def predict_pfa(model, df, skill_col):
    X = df[[skill_col, "prior_correct_skill", "prior_incorrect_skill"]].copy()
    X[skill_col] = X[skill_col].astype(str)
    return model.predict_proba(X)[:, 1]
