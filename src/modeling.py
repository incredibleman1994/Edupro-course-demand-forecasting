"""
Shared modeling helpers: feature lists, preprocessing pipeline, candidate models.

Used by train.py (cross-validated evaluation) and by the Streamlit app
(re-fits the final models on start-up so no pickled files can go stale).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_prep import correlation_prune

SEED = 42
TARGETS = ["Enrollments", "Revenue"]
CAT_COLS = ["CourseCategory"]
MODEL_NAMES = [
    "Mean baseline",
    "Linear Regression",
    "Ridge",
    "Lasso",
    "Random Forest",
    "Gradient Boosting",
]


def feature_lists(table: pd.DataFrame, threshold: float = 0.90):
    """Numeric features surviving the redundancy filter + categorical features."""
    num_cols, dropped = correlation_prune(table, threshold=threshold)
    return num_cols, list(CAT_COLS), dropped


def make_pipeline(estimator, num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    return Pipeline([("pre", pre), ("model", estimator)])


def candidate_models(seed: int = SEED) -> dict:
    """Baseline, linear (regularised) and ensemble models.

    Ridge/Lasso choose their penalty by internal CV; the two ensembles are tuned
    with a small inner grid search (so tuning happens *inside* each outer fold ->
    no leakage from the evaluation folds).
    """
    rf = GridSearchCV(
        RandomForestRegressor(n_estimators=150, random_state=seed),
        {"max_depth": [3, None], "min_samples_leaf": [2, 5]},
        cv=3, scoring="neg_mean_squared_error", n_jobs=-1,
    )
    gb = GridSearchCV(
        GradientBoostingRegressor(n_estimators=100, subsample=0.8, random_state=seed),
        {"learning_rate": [0.03, 0.1], "max_depth": [2, 3]},
        cv=3, scoring="neg_mean_squared_error", n_jobs=-1,
    )
    return {
        "Mean baseline": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Ridge": RidgeCV(alphas=np.logspace(-2, 3, 30)),
        "Lasso": LassoCV(cv=5, random_state=seed, max_iter=100000),
        "Random Forest": rf,
        "Gradient Boosting": gb,
    }


def fit_models(table: pd.DataFrame, target: str, names: list[str] | None = None):
    """Fit the requested models on ALL courses; returns {name: fitted pipeline}."""
    num_cols, cat_cols, _ = feature_lists(table)
    X, y = table[num_cols + cat_cols], table[target]
    out = {}
    for name, est in candidate_models().items():
        if names and name not in names:
            continue
        out[name] = make_pipeline(clone(est), num_cols, cat_cols).fit(X, y)
    return out


def metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_true - y_pred
    ss_res, ss_tot = (err ** 2).sum(), ((y_true - y_true.mean()) ** 2).sum()
    return {
        "MAE": float(np.abs(err).mean()),
        "RMSE": float(np.sqrt((err ** 2).mean())),
        "R2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
    }
