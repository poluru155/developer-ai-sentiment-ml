"""Tests for the model zoo: ordinal wrapper guarantees, native-categorical LightGBM, and a fit/predict smoke test."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from devsurvey import config as C
from devsurvey import features as F
from devsurvey import models as M
from devsurvey import pipeline as P


def ordinal_toy(n: int = 600, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """One informative feature that drives a 5-level ordered outcome through latent noise."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    latent = 1.6 * x[:, 0] + rng.logistic(size=n)
    y = np.digitize(latent, [-2.0, -0.7, 0.7, 2.0]) + 1  # levels 1..5
    return x, y


def test_cumulative_ordinal_probabilities_are_valid_and_ordered():
    x, y = ordinal_toy()
    model = M.CumulativeOrdinal(base=LogisticRegression()).fit(x, y)
    proba = model.predict_proba(x)
    assert proba.shape == (len(x), 5)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert (proba >= 0).all()
    # The informative feature must push probability mass up the scale: expected level increases with x0.
    expected = proba @ model.classes_
    assert np.corrcoef(expected, x[:, 0])[0, 1] > 0.8


def test_cumulative_ordinal_repairs_crossing_thresholds():
    """If two binary models disagree (P(y>3) > P(y>2)) the wrapper must still return a valid distribution."""

    class Fixed:
        def __init__(self, p):
            self.p = p

        def predict_proba(self, X):
            return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])

    model = M.CumulativeOrdinal()
    model.classes_ = np.array([1, 2, 3])
    model.models_ = [Fixed(0.3), Fixed(0.6)]  # P(y>1)=0.3 but P(y>2)=0.6: impossible
    proba = model.predict_proba(np.zeros((2, 1)))
    assert np.allclose(proba.sum(axis=1), 1.0) and (proba >= 0).all()


def test_lgbm_categorical_treats_negative_codes_as_missing_and_survives_unseen_levels():
    rng = np.random.default_rng(1)
    train = pd.DataFrame({"num": rng.normal(size=400), "cat": rng.integers(0, 4, 400).astype(float)})
    y = ((train["cat"] == 2) ^ (train["num"] > 1)).astype(int)
    model = M.LGBMCategorical(categorical_columns=("cat",), n_estimators=40, min_child_samples=5).fit(train, y)
    test = pd.DataFrame({"num": [0.0, 0.0, 0.0], "cat": [2.0, -2.0, 99.0]})  # known, missing, unseen
    proba = model.predict_proba(test)
    assert proba.shape == (3, 2) and np.isfinite(proba).all()
    assert proba[0, 1] > proba[1, 1]  # a known high-risk level beats a missing one


@pytest.fixture(scope="module")
def sample():
    if not C.RAW_CSV.exists():
        pytest.skip("raw survey file not present")
    P.prepare()
    train = P.load_train().sample(1500, random_state=0).reset_index(drop=True)
    return train, F.feature_set("+attitudes", train)


@pytest.mark.parametrize("spec", [s for s in M.ZOO if s.name != "Stacked ensemble"], ids=lambda s: s.name)
def test_every_zoo_model_fits_and_returns_valid_probabilities(spec, sample):
    train, cols = sample
    model = spec.build(train, cols).fit(train[cols], train[C.TARGET_BINARY])
    proba = model.predict_proba(train[cols])[:, 1]
    assert proba.shape == (len(train),) and np.isfinite(proba).all()
    assert ((proba >= 0) & (proba <= 1)).all()


def test_stacked_ensemble_fits(sample):
    train, cols = sample
    spec = M.ZOO_BY_NAME["Stacked ensemble"]
    small = train.iloc[:600]
    model = spec.build(small, cols).fit(small[cols], small[C.TARGET_BINARY])
    assert model.predict_proba(small[cols]).shape == (600, 2)


@pytest.mark.parametrize("spec", M.ORDINAL_ZOO, ids=lambda s: s.name)
def test_ordinal_zoo_returns_five_class_distributions(spec, sample):
    train, cols = sample
    model = spec.build(train, cols).fit(train[cols], train[C.TARGET_ORDINAL].astype(int))
    proba = model.predict_proba(train[cols])
    assert proba.shape == (len(train), 5) and np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_models_beat_the_prior_on_real_data(sample):
    """A sanity floor: a boosted model must beat the do-nothing baseline on held-out rows."""
    from sklearn.metrics import roc_auc_score

    train, cols = sample
    fit, hold = train.iloc[:1100], train.iloc[1100:]
    model = M.ZOO_BY_NAME["LightGBM"].build(fit, cols).fit(fit[cols], fit[C.TARGET_BINARY])
    auc = roc_auc_score(hold[C.TARGET_BINARY], model.predict_proba(hold[cols])[:, 1])
    assert auc > 0.7
