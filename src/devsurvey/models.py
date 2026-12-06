"""The model zoo: every candidate algorithm, built as a leakage-safe sklearn pipeline.

Design
------
* A :class:`ModelSpec` bundles a name, an algorithm family and a ``build`` function that returns an *unfitted*
  ``Pipeline(preprocessor, estimator)``. Because the preprocessor lives inside the pipeline, cross-validation fits
  imputers, scalers and encoders on training folds only.
* Hyperparameters here are sensible **defaults**, deliberately not tuned: the comparison stage asks "which family
  suits this data", and :mod:`devsurvey.tune` then tunes the few that matter.
* :class:`CumulativeOrdinal` turns any binary classifier into an ordinal one (Frank & Hall, 2001), so the 5-level
  sentiment scale is modelled as an ordered scale and not as five unrelated classes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline

from . import config as C
from . import features as F

N_JOBS = 2  # models stay light on CPU so several jobs can share the machine


class LGBMCategorical(BaseEstimator, ClassifierMixin):
    """LightGBM that uses its *native* categorical splits on the columns coded by ``features.tree_preprocessor``.

    Native handling lets the booster group categories by their effect on the target instead of treating arbitrary
    integer codes as ordered numbers, which is both more accurate and more faithful for variables like Country or Role.
    Negative codes (missing / unseen) are mapped to NaN so they never form a spurious category.
    """

    def __init__(self, categorical_columns: tuple[str, ...] = (), **lgb_params):
        self.categorical_columns = categorical_columns
        self.lgb_params = lgb_params

    def get_params(self, deep: bool = True) -> dict:
        return {"categorical_columns": self.categorical_columns, **self.lgb_params}

    def set_params(self, **params) -> LGBMCategorical:
        if "categorical_columns" in params:
            self.categorical_columns = params.pop("categorical_columns")
        self.lgb_params = {**self.lgb_params, **params}
        return self

    def _frame(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col in self.categorical_columns:
            known = X[col].isin(self.categories_[col])  # negative (missing) and never-seen codes both become NaN
            X[col] = pd.Categorical(X[col].where(known), categories=self.categories_[col])
        return X

    def fit(self, X: pd.DataFrame, y) -> LGBMCategorical:
        self.categories_ = {c: sorted(X.loc[X[c] >= 0, c].unique()) for c in self.categorical_columns}
        self.model_ = lgb.LGBMClassifier(verbose=-1, **self.lgb_params)
        self.model_.fit(self._frame(X), y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(self._frame(X))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class CumulativeOrdinal(BaseEstimator, ClassifierMixin):
    """Ordinal classifier from K-1 binary models of P(y > k) (Frank & Hall 2001).

    Each binary model answers "is the level above k?". Class probabilities are the differences of consecutive
    cumulative probabilities. Independent binary models can disagree (P(y>3) > P(y>2)), so the cumulative
    probabilities are forced to be non-increasing before differencing, which guarantees valid probabilities.
    """

    def __init__(self, base: BaseEstimator | None = None):
        self.base = base

    def fit(self, X, y) -> CumulativeOrdinal:
        y = np.asarray(y)
        self.classes_ = np.sort(np.unique(y))
        self.models_ = [clone(self.base).fit(X, (y > k).astype(int)) for k in self.classes_[:-1]]
        return self

    def predict_proba(self, X) -> np.ndarray:
        gt = np.column_stack([m.predict_proba(X)[:, 1] for m in self.models_])  # P(y > k) for each threshold
        gt = np.minimum.accumulate(gt, axis=1)  # enforce P(y>k) non-increasing in k
        cum = np.column_stack([np.ones(len(gt)), gt, np.zeros(len(gt))])
        proba = np.clip(cum[:, :-1] - cum[:, 1:], 0.0, 1.0)
        return proba / proba.sum(axis=1, keepdims=True)

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


@dataclass(frozen=True)
class ModelSpec:
    """A named candidate: how to build it and which family it belongs to."""

    name: str
    family: str
    build: Callable[[pd.DataFrame, list[str]], Pipeline]


# ---------------------------------------------------------------------------------------------------------------------
# Estimator factories (defaults)
# ---------------------------------------------------------------------------------------------------------------------
def lgbm_params(**overrides) -> dict:
    base = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 30,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "n_jobs": N_JOBS,
        "random_state": C.SEED,
    }
    return {**base, **overrides}


def xgb_params(**overrides) -> dict:
    base = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "reg_lambda": 1.0,
        "n_jobs": N_JOBS,
        "random_state": C.SEED,
        "tree_method": "hist",
        "eval_metric": "logloss",
        "verbosity": 0,
    }
    return {**base, **overrides}


def _tree_pipe(df: pd.DataFrame, cols: list[str], estimator_factory) -> Pipeline:
    pre, cat_positions = F.tree_preprocessor(df, cols)
    return make_pipeline(pre, estimator_factory(cat_positions))


def _linear_pipe(df: pd.DataFrame, cols: list[str], estimator) -> Pipeline:
    return make_pipeline(F.linear_preprocessor(df, cols), estimator)


def build_lightgbm(df: pd.DataFrame, cols: list[str], **overrides) -> Pipeline:
    _, categorical = F.split_types(df, cols)
    pre, _ = F.tree_preprocessor(df, cols)
    return make_pipeline(pre, LGBMCategorical(categorical_columns=tuple(categorical), **lgbm_params(**overrides)))


def build_xgboost(df: pd.DataFrame, cols: list[str], **overrides) -> Pipeline:
    return _tree_pipe(df, cols, lambda _: xgb.XGBClassifier(**xgb_params(**overrides)))


def build_hist_gb(df: pd.DataFrame, cols: list[str], **overrides) -> Pipeline:
    params = {
        "max_iter": 300,
        "learning_rate": 0.06,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 30,
        "l2_regularization": 1.0,
        "random_state": C.SEED,
    } | overrides
    return _tree_pipe(df, cols, lambda cat: HistGradientBoostingClassifier(categorical_features=cat, **params))


def build_logistic(df: pd.DataFrame, cols: list[str], **overrides) -> Pipeline:
    return _linear_pipe(df, cols, LogisticRegression(max_iter=2000, **({"C": 1.0} | overrides)))


def build_elastic_net(df: pd.DataFrame, cols: list[str], **overrides) -> Pipeline:
    params = {
        "solver": "saga",
        "l1_ratio": 0.5,
        "C": 0.5,
        "tol": 1e-3,
        "max_iter": 5000,
        "random_state": C.SEED,
    } | overrides  # 0 < l1_ratio < 1 selects elastic net
    return _linear_pipe(df, cols, LogisticRegression(**params))


def build_random_forest(df: pd.DataFrame, cols: list[str], **overrides) -> Pipeline:
    params = {
        "n_estimators": 400,
        "min_samples_leaf": 5,
        "max_features": "sqrt",
        "n_jobs": N_JOBS,
        "random_state": C.SEED,
    } | overrides
    return _tree_pipe(df, cols, lambda _: RandomForestClassifier(**params))


def build_extra_trees(df: pd.DataFrame, cols: list[str], **overrides) -> Pipeline:
    params = {
        "n_estimators": 400,
        "min_samples_leaf": 5,
        "max_features": "sqrt",
        "n_jobs": N_JOBS,
        "random_state": C.SEED,
    } | overrides
    return _tree_pipe(df, cols, lambda _: ExtraTreesClassifier(**params))


def build_mlp(df: pd.DataFrame, cols: list[str], **overrides) -> Pipeline:
    params = {
        "hidden_layer_sizes": (64, 32),
        "alpha": 1e-2,
        "early_stopping": True,
        "n_iter_no_change": 12,
        "max_iter": 300,
        "random_state": C.SEED,
    } | overrides
    return _linear_pipe(df, cols, MLPClassifier(**params))


def build_dummy(df: pd.DataFrame, cols: list[str]) -> Pipeline:
    return _linear_pipe(df, cols, DummyClassifier(strategy="prior"))


def build_stack(df: pd.DataFrame, cols: list[str]) -> Pipeline:
    """Stacked ensemble: out-of-fold predictions of four diverse learners are blended by a logistic regression.

    Each base learner is a full pipeline with its own preprocessing, so the stack sees raw columns and keeps the
    leakage guarantees of the individual models.
    """
    estimators = [
        ("logistic", build_logistic(df, cols)),
        ("lightgbm", build_lightgbm(df, cols)),
        ("xgboost", build_xgboost(df, cols)),
        ("mlp", build_mlp(df, cols)),
    ]
    return make_pipeline(
        StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(max_iter=1000),
            cv=5,
            stack_method="predict_proba",
            n_jobs=1,
        )
    )


ZOO: list[ModelSpec] = [
    ModelSpec("Prior (dummy)", "baseline", build_dummy),
    ModelSpec("Logistic (L2)", "linear", build_logistic),
    ModelSpec("Logistic (elastic net)", "linear", build_elastic_net),
    ModelSpec("Random forest", "bagging", build_random_forest),
    ModelSpec("Extra trees", "bagging", build_extra_trees),
    ModelSpec("HistGradientBoosting", "boosting", build_hist_gb),
    ModelSpec("XGBoost", "boosting", build_xgboost),
    ModelSpec("LightGBM", "boosting", build_lightgbm),
    ModelSpec("MLP", "neural", build_mlp),
    ModelSpec("Stacked ensemble", "ensemble", build_stack),
]
ZOO_BY_NAME = {m.name: m for m in ZOO}


# Ordinal candidates: the 5-level scale as an ordered outcome (cumulative decomposition) versus unordered classes.
def build_ordinal(df: pd.DataFrame, cols: list[str], base: str = "lightgbm") -> Pipeline:
    """Frank & Hall ordinal wrapper around a boosted-tree or logistic base learner."""
    template = {"lightgbm": build_lightgbm, "logistic": build_logistic}[base](df, cols)
    pre, estimator = template.steps[0][1], template.steps[1][1]
    return make_pipeline(pre, CumulativeOrdinal(base=estimator))


def build_multiclass_lightgbm(df: pd.DataFrame, cols: list[str]) -> Pipeline:
    """Same booster, five unordered classes: the control that shows what the ordinal structure buys."""
    _, categorical = F.split_types(df, cols)
    pre, _ = F.tree_preprocessor(df, cols)
    return make_pipeline(
        pre, LGBMCategorical(categorical_columns=tuple(categorical), **lgbm_params(objective="multiclass"))
    )


ORDINAL_ZOO: list[ModelSpec] = [
    ModelSpec("Multiclass LightGBM", "unordered", build_multiclass_lightgbm),
    ModelSpec("Ordinal LightGBM", "ordinal", lambda d, c: build_ordinal(d, c, "lightgbm")),
    ModelSpec("Ordinal logistic", "ordinal", lambda d, c: build_ordinal(d, c, "logistic")),
]
