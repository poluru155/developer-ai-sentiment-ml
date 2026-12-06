"""Tests for model comparison and tuning: split invariants, interval/test maths, and search-space validity."""

import numpy as np
import optuna
import pandas as pd
import pytest

from devsurvey import compare as K
from devsurvey import config as C
from devsurvey import features as F
from devsurvey import models as M
from devsurvey import pipeline as P
from devsurvey import tune as T


@pytest.fixture(scope="module")
def train():
    if not C.RAW_CSV.exists():
        pytest.skip("raw survey file not present")
    P.prepare()
    return P.load_train().sample(1000, random_state=0).reset_index(drop=True)


def test_splits_repeat0_validation_folds_partition_the_data(train):
    splits = K.make_splits(train)
    assert len(splits) == K.N_FOLDS
    first_repeat = np.concatenate([va for _, va in splits[: K.N_SPLITS]])
    assert sorted(first_repeat) == list(range(len(train)))  # every row validated exactly once


def test_splits_never_overlap_within_a_fold_and_are_stratified(train):
    for tr, va in K.make_splits(train):
        assert set(tr).isdisjoint(va)
        gap = abs(
            train.iloc[tr][C.TARGET_ORDINAL].value_counts(normalize=True)
            - train.iloc[va][C.TARGET_ORDINAL].value_counts(normalize=True)
        ).max()
        assert gap < 0.05


def test_summary_interval_is_wider_than_naive_and_ordered():
    rng = np.random.default_rng(0)
    folds = pd.DataFrame({"model": ["a"] * 10, "fold": range(10), "roc_auc": 0.8 + rng.normal(0, 0.01, 10)})
    s = K.summarise(folds, "roc_auc", n_train=9000, n_val=1000).iloc[0]
    naive_half = 2.262 * folds["roc_auc"].std(ddof=1) / np.sqrt(10)
    assert s["lo"] < s["mean"] < s["hi"]
    assert (s["hi"] - s["lo"]) / 2 > naive_half  # fold dependence widens the interval


def test_pairwise_tests_flag_a_large_consistent_gap_and_not_noise():
    rng = np.random.default_rng(1)
    base = 0.75 + rng.normal(0, 0.004, 10)
    folds = pd.concat(
        [
            pd.DataFrame({"model": "good", "fold": range(10), "roc_auc": base + 0.03}),
            pd.DataFrame({"model": "bad", "fold": range(10), "roc_auc": base}),
            pd.DataFrame({"model": "twin", "fold": range(10), "roc_auc": base + rng.normal(0, 0.004, 10)}),
        ]
    )
    t = K.pairwise_tests(folds, "roc_auc", 9000, 1000).set_index(["a", "b"])
    assert t.loc[("bad", "good"), "p_holm"] < 0.05
    assert t.loc[("bad", "twin"), "p_holm"] > 0.05
    assert (t["p_holm"] >= t["p_raw"]).all()


@pytest.mark.parametrize("model", list(T.TRIALS))
def test_search_space_builds_a_valid_pipeline(model, train):
    """A mid-range FixedTrial must give parameters the builder accepts, for every tuned model."""
    study = optuna.create_study()
    trial = study.ask()
    params = T.suggest(trial, model)
    cols = F.feature_set("+attitudes", train)
    fitted = T.build(model, train, cols, params).fit(train[cols], train[C.TARGET_BINARY].astype(int))
    assert fitted.predict_proba(train[cols]).shape == (len(train), 2)


def test_cv_score_returns_plausible_loss_and_auc(train):
    cols = F.feature_set("+attitudes", train)
    folds = T.make_folds(train, 3, seed=0)
    loss, auc = T.cv_score("Logistic (elastic net)", train, cols, {}, folds)
    prior_loss = -(
        train[C.TARGET_BINARY].mean() * np.log(train[C.TARGET_BINARY].mean())
        + (1 - train[C.TARGET_BINARY].mean()) * np.log(1 - train[C.TARGET_BINARY].mean())
    )
    assert loss < prior_loss  # beats the do-nothing probability
    assert auc > 0.7


def test_pruner_stops_a_bad_trial_early(train):
    """A trial that reports terrible intermediate values after good ones must be pruned."""
    study = optuna.create_study(pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=0))
    for _ in range(4):
        t = study.ask()
        t.report(0.5, 0)
        study.tell(t, 0.5)
    bad = study.ask()
    bad.report(5.0, 0)
    assert bad.should_prune()


def test_tuning_is_reproducible_for_a_fixed_seed(train):
    cols = F.feature_set("context", train)
    folds = T.make_folds(train, 3, seed=0)
    a = T.tune_model("Logistic (elastic net)", train, cols, 6, folds, seed=7).best_value
    b = T.tune_model("Logistic (elastic net)", train, cols, 6, folds, seed=7).best_value
    assert a == pytest.approx(b)


def test_ordinal_zoo_models_exist_for_the_comparison():
    assert {s.family for s in M.ORDINAL_ZOO} == {"unordered", "ordinal"}
