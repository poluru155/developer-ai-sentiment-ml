"""Tests for the foundation: features, split discipline and evaluation statistics."""

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import make_pipeline

from devsurvey import config as C
from devsurvey import evaluate as E
from devsurvey import features as F
from devsurvey import pipeline as P
from devsurvey import viz


# --- evaluation statistics -------------------------------------------------------------------------------------------
def test_ece_is_zero_for_perfectly_calibrated_and_large_for_overconfident():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 20000)
    y = (rng.uniform(0, 1, 20000) < p).astype(int)
    assert E.expected_calibration_error(y, p) < 0.02
    assert E.expected_calibration_error(y, np.clip(p * 1.0, 0, 1) ** 0.2) > 0.1  # pushed towards 1


def test_binary_metrics_perfect_and_random():
    y = np.array([0, 0, 1, 1])
    assert E.binary_metrics(y, np.array([0.1, 0.2, 0.8, 0.9]))["roc_auc"] == 1.0
    rng = np.random.default_rng(1)
    yy = rng.integers(0, 2, 4000)
    assert abs(E.binary_metrics(yy, rng.uniform(size=4000))["roc_auc"] - 0.5) < 0.04


def test_ordinal_metrics_reward_near_misses():
    classes = np.array([1, 2, 3, 4, 5])
    y = np.array([5, 5, 5, 5])
    near = np.tile([0, 0, 0, 0.9, 0.1], (4, 1))
    far = np.tile([0.9, 0.1, 0, 0, 0], (4, 1))
    assert E.ordinal_metrics(y, near, classes)["mae"] < E.ordinal_metrics(y, far, classes)["mae"]


def test_bootstrap_ci_contains_estimate_and_is_ordered():
    rng = np.random.default_rng(2)
    p = rng.uniform(size=500)
    y = (rng.uniform(size=500) < p).astype(int)
    est, lo, hi = E.bootstrap_ci(lambda a, b: E.binary_metrics(a, b)["roc_auc"], y, p, n_boot=200)
    assert lo <= est <= hi


def test_corrected_ttest_is_more_conservative_than_plain():
    from scipy import stats

    diffs = np.array([0.011, 0.009, 0.012, 0.010, 0.008, 0.013, 0.010, 0.011, 0.009, 0.012])
    _, p_corrected = E.corrected_resampled_ttest(diffs, n_train=9000, n_test=1000)
    p_plain = stats.ttest_1samp(diffs, 0).pvalue
    assert p_corrected > p_plain


def test_holm_is_monotone_and_never_below_raw():
    raw = [0.01, 0.04, 0.03, 0.5]
    adj = E.holm_adjust(raw)
    assert all(a >= r for a, r in zip(adj, raw, strict=False))
    assert adj[0] == pytest.approx(0.04)  # 4 * 0.01


def test_wilson_interval_is_inside_unit_range_and_shrinks_with_n():
    lo1, hi1 = viz.wilson_ci(5, 10)
    lo2, hi2 = viz.wilson_ci(500, 1000)
    assert 0 <= lo1 < hi1 <= 1 and (hi2 - lo2) < (hi1 - lo1)


# --- feature logic ---------------------------------------------------------------------------------------------------
def toy_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [1, 2, 3, np.nan],
            "Country": ["a", "b", None, "a"],
            "CodeMain": ["x"] * 4,
            "Employment": ["y"] * 4,
            "years_code": [1.0, 2.0, np.nan, 4.0],
            "AISelect__chat": [1.0, 0.0, 1.0, 1.0],
            "AITrust": ["t1", "t2", "t1", None],
            "ai_daily": [1.0, 2.0, 3.0, 4.0],
        }
    )


def test_feature_sets_are_nested():
    df = toy_frame()
    sizes = [len(F.feature_set(n, df)) for n in ("context", "+usage", "+org_policy", "+attitudes")]
    assert sizes == sorted(sizes) and sizes[0] < sizes[-1]
    assert set(F.feature_set("context", df)) <= set(F.feature_set("+attitudes", df))


def test_tree_preprocessor_encodes_missing_categories_as_negative_codes():
    df = toy_frame()
    cols = ["age", "Country", "AITrust"]
    pre, cat_pos = F.tree_preprocessor(df, cols)
    out = pre.fit_transform(df[cols])
    assert (out["Country"][2] < 0) and (out["AITrust"][3] < 0)  # missing -> negative code
    assert cat_pos == [1, 2]


def test_linear_preprocessor_has_no_missing_and_adds_indicators():
    df = toy_frame()
    cols = ["age", "years_code", "Country"]
    out = F.linear_preprocessor(df, cols).fit_transform(df[cols])
    assert not out.isna().any().any()
    assert any("missingindicator" in c for c in out.columns)


def test_preprocessor_fit_on_train_does_not_change_when_test_changes():
    """Leakage guard: statistics are learned from the training rows only."""
    df = toy_frame()
    cols = ["age", "years_code"]
    pre = F.linear_preprocessor(df, cols)
    pre.fit(df[cols].iloc[:3])
    a = pre.transform(df[cols].iloc[:3])
    pre2 = F.linear_preprocessor(df, cols)
    pre2.fit(df[cols].iloc[:3])
    changed = df[cols].copy()
    changed.iloc[3] = [999, 999]  # edit a held-out row
    assert np.allclose(a.to_numpy(), pre2.transform(changed.iloc[:3]).to_numpy())


# --- real data / split discipline -----------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def prepared():
    if not C.RAW_CSV.exists():
        pytest.skip("raw survey file not present")
    P.prepare()
    return P.load_split()


def test_split_is_disjoint_complete_and_stratified(prepared):
    train, test = prepared
    assert set(train[C.ID_COL]).isdisjoint(set(test[C.ID_COL]))
    assert len(train) + len(test) == 14428 - 170
    gap = (
        (train[C.TARGET_ORDINAL].value_counts(normalize=True) - test[C.TARGET_ORDINAL].value_counts(normalize=True))
        .abs()
        .max()
    )
    assert gap < 0.005


def test_split_is_reproducible(prepared):
    first = set(prepared[1][C.ID_COL])
    P.prepare()
    assert set(P.load_split()[1][C.ID_COL]) == first


def test_real_feature_sets_have_no_target_leakage(prepared):
    train, _ = prepared
    forbidden = {C.TARGET_ORDINAL, C.TARGET_BINARY, "sentiment_label", "answered_sentiment", "in_ai_branch", C.ID_COL}
    for name in ("context", "+usage", "+org_policy", "+attitudes"):
        assert not forbidden & set(F.feature_set(name, train))


def test_pipeline_fits_end_to_end_on_real_data(prepared):
    from sklearn.linear_model import LogisticRegression

    train, _ = prepared
    cols = F.feature_set("+attitudes", train)
    model = make_pipeline(F.linear_preprocessor(train, cols), LogisticRegression(max_iter=300))
    model.fit(train[cols], train[C.TARGET_BINARY])
    assert E.binary_metrics(train[C.TARGET_BINARY], model.predict_proba(train[cols])[:, 1])["roc_auc"] > 0.7


def test_corrected_ttest_handles_zero_variance_differences():
    """A perfectly consistent gap is overwhelming evidence; an exactly-zero gap is none (regression test)."""
    t, p = E.corrected_resampled_ttest(np.full(10, 0.03), n_train=9000, n_test=1000)
    assert p < 1e-12 and t > 1e6  # essentially certain; exact zero variance maps to inf/0 in the function
    t0, p0 = E.corrected_resampled_ttest(np.zeros(10), n_train=9000, n_test=1000)
    assert (t0, p0) == (0.0, 1.0)
