"""Known-answer and invariant tests for the observational-causal module.

Most tests use a synthetic world where the true effect is known by construction, so a wrong estimator, a wrong
influence function or a leaky confounder set fails loudly instead of merely "running".
"""

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from threadpoolctl import threadpool_limits

from devsurvey import causal as K
from devsurvey import config as C

N = 30_000
TRUE_SLOPE = 0.8  # confounder -> treatment strength
EFFECT_LOGIT = 0.6  # treatment shifts the outcome logit by this much


@pytest.fixture(autouse=True, scope="module")
def _limit_threads():
    """Boosting oversubscribes OpenMP threads on a shared machine and gets 10x slower; cap like run() does."""
    with threadpool_limits(limits=K.MAX_WORKERS):
        yield


@pytest.fixture(scope="module")
def world() -> dict[str, np.ndarray]:
    """Confounded binary world with known propensity, known outcome probabilities and the true sample ATE."""
    rng = np.random.default_rng(7)
    x = rng.normal(size=N)
    propensity = expit(TRUE_SLOPE * x)
    arm = (rng.uniform(size=N) < propensity).astype(float)
    p1, p0 = expit(EFFECT_LOGIT + x), expit(x)  # x raises both treatment and outcome: confounding
    outcome = (rng.uniform(size=N) < np.where(arm == 1, p1, p0)).astype(float)
    return {"x": x, "arm": arm, "outcome": outcome, "e": propensity, "p1": p1, "p0": p0, "ate": float(np.mean(p1 - p0))}


def _nuisances(e, mu0, mu1) -> K.Nuisances:
    return K.Nuisances(np.asarray(e, float), np.asarray(mu0, float), np.asarray(mu1, float))


# --- estimators ---------------------------------------------------------------------------------------------------
def test_naive_is_confounded_but_aipw_with_oracle_nuisances_recovers_truth(world):
    naive = K.effect_from_scores(
        "n", "naive", "none", *K.hajek_scores(world["arm"], world["outcome"], np.full(N, world["arm"].mean()))
    )
    aipw = K.effect_from_scores(
        "a",
        "aipw",
        "oracle",
        *K.aipw_scores(world["arm"], world["outcome"], _nuisances(world["e"], world["p0"], world["p1"])),
    )
    assert naive.estimate - world["ate"] > 0.03  # positive confounding inflates the raw gap
    assert abs(aipw.estimate - world["ate"]) < 3 * aipw.se
    assert aipw.lo < world["ate"] < aipw.hi


def test_aipw_is_doubly_robust_to_one_wrong_nuisance(world):
    arm, outcome = world["arm"], world["outcome"]
    flat = np.full(N, outcome.mean())
    wrong_outcome = K.effect_from_scores(
        "a", "aipw", "x", *K.aipw_scores(arm, outcome, _nuisances(world["e"], flat, flat))
    )
    wrong_propensity = K.effect_from_scores(
        "a", "aipw", "x", *K.aipw_scores(arm, outcome, _nuisances(np.full(N, arm.mean()), world["p0"], world["p1"]))
    )
    assert abs(wrong_outcome.estimate - world["ate"]) < 3.5 * wrong_outcome.se
    assert abs(wrong_propensity.estimate - world["ate"]) < 3.5 * wrong_propensity.se


def test_hajek_ipw_with_true_propensity_is_unbiased_and_removes_confounding(world):
    ipw = K.effect_from_scores("i", "ipw", "oracle", *K.hajek_scores(world["arm"], world["outcome"], world["e"]))
    assert abs(ipw.estimate - world["ate"]) < 3.5 * ipw.se


def test_regression_adjustment_has_no_interval_but_a_point_estimate(world):
    effect = K.effect_from_scores("r", "regression", "oracle", world["p1"], world["p0"], interval=False)
    assert effect.estimate == pytest.approx(world["ate"])
    assert not effect.has_interval
    assert effect.as_pp()["ci_pp"] is None


def test_risk_ratio_matches_ratio_of_means_and_ci_brackets_it():
    rng = np.random.default_rng(0)
    psi1 = rng.binomial(1, 0.6, 5000).astype(float)
    psi0 = rng.binomial(1, 0.4, 5000).astype(float)
    effect = K.effect_from_scores("e", "aipw", "x", psi1, psi0)
    assert effect.risk_ratio == pytest.approx(psi1.mean() / psi0.mean())
    assert effect.rr_lo < effect.risk_ratio < effect.rr_hi
    assert effect.lo < effect.estimate < effect.hi


def test_interval_coverage_of_oracle_aipw_is_near_nominal():
    rng = np.random.default_rng(11)
    hits = 0
    reps = 200
    for _ in range(reps):
        x = rng.normal(size=1500)
        e = expit(0.8 * x)
        arm = (rng.uniform(size=1500) < e).astype(float)
        p1, p0 = expit(0.6 + x), expit(x)
        y = (rng.uniform(size=1500) < np.where(arm == 1, p1, p0)).astype(float)
        eff = K.effect_from_scores("a", "aipw", "o", *K.aipw_scores(arm, y, _nuisances(e, p0, p1)))
        hits += eff.lo <= np.mean(p1 - p0) <= eff.hi
    assert 0.90 <= hits / reps <= 0.99


# --- sensitivity analysis -----------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("rr", "expected"), [(2.0, 2 + np.sqrt(2)), (0.5, 2 + np.sqrt(2)), (1.0, 1.0), (3.9, 3.9 + np.sqrt(3.9 * 2.9))]
)
def test_e_value_known_answers_and_symmetry(rr, expected):
    assert K.e_value(rr) == pytest.approx(expected)


def test_e_value_for_ci_is_one_when_interval_covers_null_else_uses_nearest_limit():
    assert K.e_value_for_ci(1.2, 0.9, 1.5) == 1.0
    assert K.e_value_for_ci(1.5, 1.2, 1.9) == pytest.approx(K.e_value(1.2))
    assert K.e_value_for_ci(0.7, 0.55, 0.9) == pytest.approx(K.e_value(0.9))


def test_evalue_curve_passes_through_the_e_value_point_and_stays_above_the_risk_ratio():
    risk_ratio = 1.6
    x, y = K.evalue_curve(risk_ratio)
    point = K.e_value(risk_ratio)
    assert np.interp(point, x, y) == pytest.approx(point, rel=1e-3)  # the curve is symmetric at x = y = E
    assert np.all(y > 1.0)
    assert np.all(x * y / (x + y - 1) == pytest.approx(risk_ratio, rel=1e-6))  # every point fully explains it away


# --- diagnostics ----------------------------------------------------------------------------------------------------
def test_weighted_smd_known_answer_and_sign():
    rng = np.random.default_rng(1)
    arm = np.repeat([1.0, 0.0], 5000)
    x = np.concatenate([rng.normal(1.0, 1.0, 5000), rng.normal(0.0, 1.0, 5000)])
    assert K.weighted_smd(x, arm) == pytest.approx(1.0, abs=0.06)
    assert K.weighted_smd(-x, arm) < 0


def test_weighted_smd_skips_missing_values():
    values = np.array([1.0, 2.0, np.nan, 5.0, 6.0, np.nan])
    arm = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    assert K.weighted_smd(values, arm) == pytest.approx((1.5 - 5.5) / np.sqrt(0.5))


def test_ipw_weights_remove_imbalance_that_exists_before_weighting(world):
    frame = pd.DataFrame({"x": world["x"]})
    nuis = _nuisances(world["e"], world["p0"], world["p1"])
    table = K.balance_table(frame, world["arm"], {"after": K.ate_weights(world["arm"], nuis)})
    assert table.loc[0, "before"] > 0.4
    assert table.loc[0, "after"] < K.SMD_THRESHOLD


def test_balance_table_takes_worst_categorical_level_and_ignores_rare_levels():
    labels = np.array(["a"] * 600 + ["b"] * 395 + ["rare"] * 5)
    arm = np.array([1.0] * 500 + [0.0] * 500)
    frame = pd.DataFrame({"g": pd.Categorical(labels)})
    table = K.balance_table(frame, arm, {})
    assert table.loc[0, "before"] > 0.1  # the 'a' level is concentrated in the treated arm
    assert "rare" not in K._indicator_columns(frame["g"])


def test_overlap_summary_flags_separable_arms():
    arm = np.array([1.0] * 100 + [0.0] * 100)
    separable = np.array([0.99] * 100 + [0.01] * 100)
    overlapping = np.full(200, 0.5)
    assert K.overlap_summary(arm, separable)["propensity_auc"] == 1.0
    assert K.overlap_summary(arm, separable)["share_outside_band"] == 1.0
    assert K.overlap_summary(arm, overlapping)["effective_n_ratio"] == pytest.approx(1.0)
    assert K.overlap_summary(arm, overlapping)["share_outside_band"] == 0.0


def test_trimming_table_is_monotone_in_rows_and_equals_full_sample_at_zero(world):
    nuis = _nuisances(world["e"], world["p0"], world["p1"])
    table = K.trimming_table(world["arm"], world["outcome"], nuis, (0.0, 0.1, 0.3))
    full = K.effect_from_scores("f", "aipw", "o", *K.aipw_scores(world["arm"], world["outcome"], nuis))
    assert table["n_kept"].is_monotonic_decreasing
    assert table.loc[0, "n_kept"] == N
    assert table.loc[0, "ate_pp"] == pytest.approx(100 * full.estimate)


# --- cross-fitting ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("learner", K.LEARNERS)
def test_cross_fit_predicts_every_row_out_of_fold_with_signal(world, learner):
    n = 4000
    frame = pd.DataFrame({"x": world["x"][:n]})
    nuis = K.cross_fit(frame, world["arm"][:n], world["outcome"][:n], learner, seed=C.SEED)
    for values in (nuis.propensity, nuis.mu0, nuis.mu1):
        assert values.shape == (n,)
        assert np.all((values > 0) & (values < 1))
    assert np.corrcoef(nuis.propensity, world["e"][:n])[0, 1] > 0.85  # recovers the true propensity
    assert np.mean(nuis.mu1 - nuis.mu0) > 0  # sign of the true effect


def test_cross_fit_is_reproducible_under_a_fixed_seed(world):
    frame = pd.DataFrame({"x": world["x"][:1500]})
    first = K.cross_fit(frame, world["arm"][:1500], world["outcome"][:1500], "logit", seed=3)
    second = K.cross_fit(frame, world["arm"][:1500], world["outcome"][:1500], "logit", seed=3)
    np.testing.assert_allclose(first.propensity, second.propensity)


def test_make_learner_rejects_unknown_kind():
    with pytest.raises(ValueError, match="unknown learner"):
        K.make_learner("forest", pd.DataFrame({"x": [0.0]}), seed=0)


# --- treatments and confounders ------------------------------------------------------------------------------------
def test_treatment_definitions_encode_the_contrasts_and_leave_other_answers_undefined():
    frame = pd.DataFrame(
        {
            "AIUse": [
                K.ORG_EXPECTS[0],
                K.ORG_EXPECTS[1],
                K.ORG_OPTIONAL[0],
                K.ORG_OPTIONAL[1],
                "Some teams actively encourage AI use, but practices vary across the organization",
                "Not sure",
                None,
            ],
            "ai_daily": [5, 4, 3, 0, 4, np.nan, 2],
        }
    )
    org = K.define_org_expectation(frame)
    assert org.tolist()[:4] == [1.0, 1.0, 0.0, 0.0]
    assert org.iloc[4:].isna().all()
    heavy = K.define_heavy_use(frame)
    assert heavy.iloc[[0, 1, 4]].tolist() == [1.0, 1.0, 1.0]
    assert heavy.iloc[[2, 3, 6]].tolist() == [0.0, 0.0, 0.0]
    assert np.isnan(heavy.iloc[5])


def test_confounders_are_pre_treatment_only():
    """Guard the central design rule: no usage, org-policy, attitude or job-satisfaction column may be adjusted for."""
    post_treatment = {
        "job_sat",
        "ai_daily",
        "AIUse",
        "AITry",
        "AITrust",
        "AIAvoid",
        "AIToolSwitch",
        "ai_complex",
        "knowledge_source_ai",
        C.TARGET_BINARY,
        C.TARGET_ORDINAL,
    }
    assert not post_treatment & set(K.CONFOUNDERS)
    assert not any(c.startswith(("AISelect", "Disruption", "AIWorkNext", "ai_freq")) for c in K.CONFOUNDERS)


def test_confounder_frame_respects_exclusions_and_types():
    df = pd.DataFrame(
        {
            c: ["x", "y"]
            if c in ("Country", "CodeMain", "Employment", "ICorPM", "Role", "Industry", "WorkSetting")
            else [1.0, np.nan]
            for c in K.CONFOUNDERS
        }
    )
    frame = K.confounder_frame(df, exclude=[K.AGE_COLUMN])
    assert K.AGE_COLUMN not in frame.columns
    assert isinstance(frame["Country"].dtype, pd.CategoricalDtype)
    assert pd.api.types.is_numeric_dtype(frame["org_size"])


# --- heterogeneity -------------------------------------------------------------------------------------------------
def test_subgroup_effects_recover_group_means_filter_small_groups_and_apply_holm():
    rng = np.random.default_rng(5)
    groups = pd.Series(["a"] * 600 + ["b"] * 600 + ["tiny"] * 20)
    psi = np.concatenate([rng.normal(0.30, 1, 600), rng.normal(-0.10, 1, 600), rng.normal(0, 1, 20)])
    table = K.subgroup_effects(psi, groups, overall=float(psi.mean()), min_n=100)
    assert set(table["group"]) == {"a", "b"}
    assert table.set_index("group").loc["a", "ate_pp"] == pytest.approx(100 * psi[:600].mean())
    assert (table["p_holm"] >= table["p_vs_overall"] - 1e-12).all()
    assert (table["p_holm"] <= 1).all()


def test_subgroup_effects_keep_categorical_band_order():
    bands = K.experience_bands(pd.Series([1.0, 3.0, 7.0, 15.0, 30.0, np.nan] * 60))
    table = K.subgroup_effects(np.zeros(len(bands)), bands, overall=0.0, min_n=10)
    assert table["group"].tolist() == list(K.EXPERIENCE_LABELS)


def test_calibration_slope_is_one_for_true_signal_and_zero_for_noise():
    rng = np.random.default_rng(2)
    tau = rng.normal(0.0, 0.1, 20_000)
    psi = tau + rng.normal(0, 1, 20_000)  # an unbiased noisy pseudo-outcome
    slope, se, _ = K.calibration_slope(psi, tau)
    assert abs(slope - 1.0) < 3.5 * se
    slope_noise, se_noise, p_noise = K.calibration_slope(rng.normal(0, 1, 20_000), tau)
    assert abs(slope_noise) < 3.5 * se_noise
    assert p_noise > 0.001


def test_calibration_table_bins_are_balanced_and_ordered_by_prediction():
    rng = np.random.default_rng(3)
    tau = rng.normal(size=1000)
    table = K.cate_calibration_table(tau + rng.normal(0, 0.2, 1000), tau, n_bins=5)
    assert table["n"].tolist() == [200] * 5
    assert table["predicted_pp"].is_monotonic_increasing
    assert table["observed_pp"].is_monotonic_increasing


def test_dr_learner_finds_signal_in_a_heterogeneous_effect():
    rng = np.random.default_rng(4)
    n = 6000
    frame = pd.DataFrame({"x": rng.normal(size=n)})
    tau = 0.4 * (frame["x"] > 0)
    psi = tau.to_numpy() + rng.normal(0, 0.6, n)
    tau_hat = K.dr_learner_cate(frame, psi, seed=1)
    slope, se, _ = K.calibration_slope(psi, tau_hat)
    assert slope > 0.5
    assert slope - 3 * se > 0  # detectably above zero


# --- negative controls and wording ---------------------------------------------------------------------------------
def test_negative_control_reading_flags_significant_and_proportionally_large_placebos():
    def effect(estimate: float, half_width: float) -> K.Effect:
        return K.Effect(
            "e",
            "nco",
            "x",
            estimate,
            half_width / K.Z_CRIT,
            estimate - half_width,
            estimate + half_width,
            1.0,
            0.9,
            1.1,
            0.5,
            0.5,
        )

    main = effect(-0.04, 0.01)
    assert "clearly non-zero" in K._negative_control_reading(main, effect(0.02, 0.01))
    assert "comparable size" in K._negative_control_reading(main, effect(-0.015, 0.02))
    assert "reassuring" in K._negative_control_reading(main, effect(0.001, 0.02))


def test_placebo_exposure_centres_on_zero_with_nominal_false_positive_rate(world):
    n = 2500
    frame = pd.DataFrame({"x": world["x"][:n]})
    result = K.placebo_exposure(frame, world["arm"][:n], world["outcome"][:n], seed=5, n_draws=12)
    assert abs(result["mean_estimate_pp"]) < 3 * result["sd_estimate_pp"] / np.sqrt(12) + 0.5
    assert result["share_ci_excluding_zero"] <= 0.25


def test_caveats_are_specific_and_wording_never_claims_causation():
    assert len(K.CAVEATS) >= 8
    joined = " ".join(K.CAVEATS).lower()
    for topic in ("reverse causation", "unmeasured", "selection", "positivity", "sutva"):
        assert topic in joined
    assert "must not be read as the effect" in joined
