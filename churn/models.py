"""Candidate models. Each returns an unfitted sklearn Pipeline that takes the raw feature frame."""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from .config import CATEGORICAL, NUMERIC, SEED

LOG_COLS = ["sessions_last_month", "sessions_3m_avg", "minutes_last_month", "minutes_3m_avg",
            "tickets_90d", "usage_trend"]


def logistic(C: float = 0.5) -> Pipeline:
    log_idx = [NUMERIC.index(c) for c in LOG_COLS]

    def _log1p_some(X):
        X = np.array(X, dtype=float, copy=True)
        X[:, log_idx] = np.log1p(np.clip(X[:, log_idx], 0, None))
        return X

    num = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                        FunctionTransformer(_log1p_some, feature_names_out="one-to-one"),
                        StandardScaler())
    pre = ColumnTransformer([
        ("num", num, NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(C=C, max_iter=3000))])


def gradient_boosting(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100,
                      l2_regularization=1.0, max_iter=600) -> Pipeline:
    pre = ColumnTransformer([
        ("num", "passthrough", NUMERIC),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-1), CATEGORICAL),
    ])
    n_num = len(NUMERIC)
    clf = HistGradientBoostingClassifier(
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        max_iter=max_iter,
        categorical_features=list(range(n_num, n_num + len(CATEGORICAL))),
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=30,
        scoring="loss",
        random_state=SEED,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


HGB_GRID = [
    dict(learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200),
    dict(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100),
    dict(learning_rate=0.03, max_leaf_nodes=63, min_samples_leaf=200, l2_regularization=3.0),
]


class UsageHeuristic:
    """What the retention team did before: flag people whose usage dropped. Baseline to beat."""

    def fit(self, X, y=None):
        return self

    def predict_proba(self, X):
        s = (1 / X["usage_trend"].fillna(1).clip(lower=0.05)) + X["tickets_90d"] + 2 * X["payment_failures_90d"]
        p = (s / (s.max() + 1e-9)).to_numpy()
        return np.c_[1 - p, p]
