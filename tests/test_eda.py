"""Known-answer tests for the EDA helpers (synthetic data with hand-computed results)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from devsurvey import eda, viz


def test_cramers_v_perfect_association_is_one():
    x = pd.Series(["a", "b", "c"] * 20)
    assert eda.cramers_v(x, x, bias_correction=False) == pytest.approx(1.0)


def test_cramers_v_two_by_two_matches_phi():
    # [[30, 10], [10, 30]]: chi2 = 20, n = 80, so V = phi = sqrt(20 / 80) = 0.5
    x = pd.Series(["a"] * 40 + ["b"] * 40)
    y = pd.Series(["u"] * 30 + ["v"] * 10 + ["u"] * 10 + ["v"] * 30)
    assert eda.cramers_v(x, y, bias_correction=False) == pytest.approx(0.5)


def test_cramers_v_independent_table_is_zero_and_correction_never_negative():
    x = pd.Series(["a"] * 30 + ["b"] * 60)
    y = pd.Series((["u"] * 10 + ["v"] * 20) + (["u"] * 20 + ["v"] * 40))  # exact independence
    assert eda.cramers_v(x, y, bias_correction=False) == pytest.approx(0.0, abs=1e-12)
    rng = np.random.default_rng(0)
    noise_x = pd.Series(rng.choice(list("abcdef"), 60))
    noise_y = pd.Series(rng.choice(list("uvwxyz"), 60))
    assert eda.cramers_v(noise_x, noise_y) >= 0.0


def test_bias_correction_shrinks_spurious_association():
    rng = np.random.default_rng(1)
    x = pd.Series(rng.choice(list("abcdefgh"), 100))
    y = pd.Series(rng.choice(list("ABCDEFGH"), 100))
    assert eda.cramers_v(x, y, bias_correction=True) < eda.cramers_v(x, y, bias_correction=False)


def test_correlation_ratio_extremes():
    groups = pd.Series(["a", "a", "b", "b"])
    assert eda.correlation_ratio(groups, pd.Series([1.0, 1.0, 3.0, 3.0])) == pytest.approx(1.0)
    assert eda.correlation_ratio(groups, pd.Series([1.0, 3.0, 1.0, 3.0])) == pytest.approx(0.0)


def test_association_picks_measure_by_type_and_matrix_is_symmetric():
    rng = np.random.default_rng(2)
    n = 400
    group = rng.choice(["a", "b", "c"], n)
    number = pd.Series(np.select([group == "a", group == "b"], [1.0, 5.0], 9.0) + rng.normal(0, 0.3, n))
    df = pd.DataFrame({"g": group, "x": number, "noise": rng.normal(size=n)})
    kinds = {"g": eda.CATEGORICAL, "x": eda.NUMERIC, "noise": eda.NUMERIC}
    matrix = eda.association_matrix(df, kinds)
    assert matrix.loc["g", "x"] > 0.95  # category fully determines the number
    assert matrix.loc["x", "noise"] < 0.15
    assert np.allclose(matrix, matrix.T)
    assert np.allclose(np.diag(matrix), 1.0)


def test_association_needs_enough_joint_answers():
    a = pd.Series(np.arange(10.0))
    assert np.isnan(eda.association(a, a, eda.NUMERIC, eda.NUMERIC))


def test_rate_table_counts_rates_and_wilson_bounds():
    groups = pd.Series(["a"] * 50 + ["b"] * 40 + ["tiny"] * 5)
    outcome = pd.Series([1] * 25 + [0] * 25 + [1] * 10 + [0] * 30 + [1] * 5)
    table = eda.rate_table(groups, outcome, min_n=30).set_index("group")
    assert list(table.index) == ["a", "b"]  # best first; 'tiny' dropped
    assert table.loc["a", ["n", "k"]].tolist() == [50, 25]
    assert table.loc["a", "rate"] == pytest.approx(0.5)
    lo, hi = viz.wilson_ci(25, 50)
    assert table.loc["a", "lo"] == pytest.approx(lo) and table.loc["a", "hi"] == pytest.approx(hi)
    assert (table["lo"] < table["rate"]).all() and (table["rate"] < table["hi"]).all()


def test_rate_table_respects_order_and_ignores_missing():
    groups = pd.Series(["x", "y", None, "x", "y"] * 20)
    outcome = pd.Series([1, 0, 1, np.nan, 1] * 20)
    table = eda.rate_table(groups, outcome, order=["y", "x"], min_n=1)
    assert table["group"].tolist() == ["y", "x"]
    assert table["n"].tolist() == [40, 20]  # NaN outcome and NaN group rows are excluded


def test_newcombe_difference_matches_newcombe_1998_example():
    # Newcombe (1998), Table II, method 10: 56/70 vs 48/80 -> 0.2000 (0.0524, 0.3339)
    diff, lo, hi = eda.newcombe_difference(56, 70, 48, 80)
    assert diff == pytest.approx(0.2)
    assert lo == pytest.approx(0.0524, abs=2e-4)
    assert hi == pytest.approx(0.3339, abs=2e-4)


def test_newcombe_difference_is_antisymmetric_and_bounded():
    d1, lo1, hi1 = eda.newcombe_difference(30, 40, 5, 40)
    d2, lo2, hi2 = eda.newcombe_difference(5, 40, 30, 40)
    assert d1 == pytest.approx(-d2) and lo1 == pytest.approx(-hi2) and hi1 == pytest.approx(-lo2)
    assert -1 <= lo1 <= d1 <= hi1 <= 1


def test_bin_values_is_left_closed_with_edges_in_the_upper_bin():
    values = pd.Series([0, 4, 5, 9, 10, 29.9, 30, 60, 61, np.nan])
    binned = eda.bin_values(values, eda.YEARS_CODE_EDGES, eda.YEARS_CODE_LABELS)
    assert binned.astype(object).tolist()[:8] == ["<5", "<5", "5-9", "5-9", "10-19", "20-29", "30+", "30+"]
    assert binned.isna().tolist()[8:] == [True, True]  # beyond the top edge and missing stay NaN


def test_bin_values_rejects_mismatched_labels():
    with pytest.raises(ValueError):
        eda.bin_values(pd.Series([1.0]), [0, 5, 10], ["only one"])


def test_selection_bounds_known_answer_and_ordering():
    bounds = eda.selection_bounds(0.6, 0.5)
    assert bounds["lower"] == pytest.approx(0.3)
    assert bounds["upper"] == pytest.approx(0.8)
    assert bounds["lower"] <= bounds["if_missing_at_random"] <= bounds["upper"]
    assert eda.selection_bounds(0.6, 1.0)["upper"] == pytest.approx(0.6)  # nobody missing: no uncertainty


def test_spearman_with_ci_is_seeded_and_brackets_estimate():
    rng = np.random.default_rng(3)
    x = pd.Series(rng.normal(size=300))
    y = x + pd.Series(rng.normal(size=300))
    first = eda.spearman_with_ci(x, y, n_boot=200, seed=5)
    again = eda.spearman_with_ci(x, y, n_boot=200, seed=5)
    assert first == again
    rho, lo, hi, n = first
    assert lo < rho < hi and n == 300 and rho > 0.5


def test_tool_combination_labels_and_missing():
    row = pd.Series(
        {
            "AISelect__general_purpose_ai_chat_tools": 1.0,
            "AISelect__ai_coding_assistants_or_coding_agents": 1.0,
            "AISelect__ai_agents_or_automated_workflows": 0.0,
        }
    )
    assert eda.tool_combination(row) == "Chat tool + Coding assistant"
    assert pd.isna(eda.tool_combination(pd.Series({"AISelect__general_purpose_ai_chat_tools": np.nan})))


def test_pain_point_table_lift_sign_and_holm_on_planted_effect():
    rng = np.random.default_rng(4)
    n = 3000
    hit = rng.integers(0, 2, n).astype(float)
    favorable = (rng.random(n) < np.where(hit == 1, 0.4, 0.7)).astype(float)
    df = pd.DataFrame(
        {
            "Disruption__missing_context": hit,
            "Disruption__outdated_apis": rng.integers(0, 2, n).astype(float),
            "favorable": favorable,
        }
    )
    table = eda.pain_point_table(df).set_index("atom")
    assert table.loc["missing_context", "lift"] == pytest.approx(-0.3, abs=0.05)
    assert table.loc["missing_context", "p_holm"] < 0.001
    assert table.loc["outdated_apis", "p_holm"] > 0.05  # no planted effect
    assert (table["p_holm"] >= table["p_value"]).all()
