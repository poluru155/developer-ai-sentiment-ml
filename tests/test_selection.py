"""Tests for the selection (non-response) module: known answers on synthetic data and split-discipline invariants."""

import numpy as np
import pandas as pd
import pytest

from devsurvey import config as C
from devsurvey import pipeline as P
from devsurvey import selection as S


def simulate(n: int = 60_000, seed: int = 0):
    """Binary covariate x drives both answering and sentiment, so the naive share is biased but IPW is not."""
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 2, n)
    propensity = np.where(x == 1, 0.8, 0.2)
    favorable_prob = np.where(x == 1, 0.8, 0.4)
    answered = (rng.uniform(size=n) < propensity).astype(int)
    favorable = (rng.uniform(size=n) < favorable_prob).astype(float)
    outcome = np.where(answered == 1, favorable, np.nan)
    truth = favorable_prob.mean()
    return x, propensity, answered, outcome, truth


def test_ipw_with_true_propensity_recovers_truth_where_naive_fails():
    x, propensity, answered, outcome, truth = simulate()
    features = x.reshape(-1, 1).astype(float)
    est = S.estimate_from_propensity(propensity, answered, outcome, features, {})
    assert abs(est.naive - truth) > 0.08  # selection really biases the naive share
    assert abs(est.ipw - truth) < 0.01


def test_constant_propensity_leaves_share_unchanged():
    x, _, answered, outcome, _ = simulate(n=5_000)
    est = S.estimate_from_propensity(np.full(len(x), 0.5), answered, outcome, x.reshape(-1, 1).astype(float), {})
    assert est.ipw == pytest.approx(est.naive)


def test_effective_sample_size_known_values():
    assert S.effective_sample_size(np.ones(100)) == pytest.approx(100)
    assert S.effective_sample_size(np.array([1.0, 0.0, 0.0, 0.0])) == pytest.approx(1.0)
    assert S.effective_sample_size(np.array([3.0, 1.0])) == pytest.approx(16 / 10)


def test_trimming_caps_at_quantile_and_never_raises_weights():
    weights = np.arange(1.0, 101.0)
    trimmed, cap = S.trim_weights(weights, weights, 0.9)
    assert cap == pytest.approx(np.quantile(weights, 0.9))
    assert trimmed.max() == pytest.approx(cap)
    assert (trimmed <= weights).all()


def test_stabilised_weights_average_one_among_responders_with_true_propensity():
    _, propensity, answered, _, _ = simulate()
    w = S.stabilised_weights(propensity, answered.mean())
    assert w[answered == 1].mean() == pytest.approx(1.0, abs=0.02)


def test_manski_bounds_arithmetic_and_limits():
    assert S.manski_bounds(0.6, 0.5) == pytest.approx((0.3, 0.8))
    assert S.manski_bounds(0.6, 1.0) == pytest.approx((0.6, 0.6))
    low, high = S.manski_bounds(0.9, 0.2)
    assert high - low == pytest.approx(0.8)  # width is always the non-response share


def test_sensitivity_curve_known_answer_and_monotone():
    silent_logit = np.full(1000, np.log(0.6 / 0.4))  # silent look-alikes would be 60% favorable
    gaps = np.array([-2.0, 0.0, 2.0])
    curve = S.sensitivity_curve(silent_logit, 0.5, 0.6, gaps)
    assert curve[1] == pytest.approx(0.6)  # gap 0 = missing at random
    assert curve[0] < curve[1] < curve[2]
    assert S.tipping_gap(gaps, curve, 0.6) == pytest.approx(0.0)
    assert np.isnan(S.tipping_gap(gaps, curve, 0.99))


def test_standardised_mean_difference_known_answer():
    indicator = np.array([1, 1, 0, 0])
    assert S.standardised_mean_difference(indicator, np.ones(4), 0.5) == pytest.approx(0.0)
    assert S.standardised_mean_difference(indicator, np.array([3.0, 3, 1, 1]), 0.5) == pytest.approx(0.5)


def test_grouped_weighted_share_hajek():
    codes = np.array([0, 0, 1, 1, -1])
    outcome = np.array([1.0, 0.0, 1.0, np.nan, 1.0])
    weights = np.array([3.0, 1.0, 2.0, 5.0, 9.0])
    share = S.grouped_weighted_share(codes, 3, outcome, weights)
    assert share[0] == pytest.approx(0.75)
    assert share[1] == pytest.approx(1.0)  # NaN outcome row is dropped
    assert np.isnan(share[2])


def test_unsupported_rows_flags_zero_response_levels_iteratively():
    cats = pd.DataFrame({"a": ["x", "x", "y", "y", "z", "z"], "b": ["p", "q", "p", "p", "q", "q"]})
    responded = np.array([1, 1, 1, 1, 0, 0])
    drop, violations = S.unsupported_rows(cats, responded)
    assert drop.tolist() == [False, False, False, False, True, True]
    assert violations[0]["covariate"] == "a" and violations[0]["level"] == "z"


def test_select_covariates_excludes_route_flags_and_sparse_columns():
    n = 200
    frame = pd.DataFrame(
        {
            "age": 1.0,
            "Country": "A",
            "CodeMain": "c",
            "Employment": "e",
            C.ID_COL: range(n),
            "in_ai_branch": 1,
            "Role": [None] * 50 + ["r"] * 150,
            "complete_extra": "v",
            "responded": 1,
        }
    )
    chosen = S.select_covariates(frame)
    assert chosen[:4] == S.CORE_COVARIATES
    assert "complete_extra" in chosen
    for banned in ["in_ai_branch", "Role", "responded", C.ID_COL]:
        assert banned not in chosen


def test_as_categories_keeps_missing_as_explicit_level_and_labels_age():
    frame = pd.DataFrame({"age": [3.0, np.nan], "Country": ["Peru", None]})
    cats = S.as_categories(frame, ["age", "Country"])
    assert cats["age"].tolist() == ["25-34", S.MISSING_LEVEL]
    assert cats["Country"].tolist() == ["Peru", S.MISSING_LEVEL]


def test_propensity_models_beat_baseline_and_are_calibrated_on_synthetic_data():
    x, _, answered, _, _ = simulate(n=6_000)
    cats = pd.DataFrame({"x": np.where(x == 1, "hi", "lo")})
    design = S.build_design(cats)
    for spec in S.candidate_specs(1):
        score = S.score_model(spec, design, answered)
        assert score.log_loss < S.baseline_log_loss(answered) - 0.05
        assert score.ece < 0.03
        assert 0.8 < score.calibration_slope < 1.2


def test_bootstrap_is_deterministic_and_covers_truth():
    x, _, answered, outcome, truth = simulate(n=4_000)
    design = S.build_design(pd.DataFrame({"x": np.where(x == 1, "hi", "lo")}))
    spec = S.candidate_specs(1)[0]
    context = S.EstimationContext(spec, design.linear_matrix, design.linear_matrix, answered, outcome, {})
    first = S.run_bootstrap(context, n_boot=20, seed=1)
    second = S.run_bootstrap(context, n_boot=20, seed=1)
    np.testing.assert_allclose(first.ipw, second.ipw)
    lo, hi = S.percentile_interval(first.ipw)
    assert lo < truth < hi


needs_data = pytest.mark.skipif(not C.RAW_CSV.exists(), reason="raw survey file not present")


@needs_data
def test_analysis_frame_exposes_labels_for_training_rows_only():
    frame = S.build_analysis_frame()
    train_ids = set(P.load_train()[C.ID_COL])
    labelled = frame.loc[frame[S.OUTCOME].notna(), C.ID_COL]
    assert set(labelled) == train_ids
    assert frame[S.RESPONDED].sum() == 14258  # responders include sealed rows, but only as an indicator


@needs_data
def test_real_population_drops_exactly_the_no_country_stratum():
    population = S.build_population(S.build_analysis_frame())
    assert [v["covariate"] for v in population.violations] == ["Country"]
    assert (population.supported["Country"].notna()).all()
    assert population.responded.min() == 0  # both classes remain, so a propensity model is identified
