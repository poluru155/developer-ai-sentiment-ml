"""Tests for the segmentation module: known answers on synthetic blobs, metric properties, selection and naming."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from devsurvey import config as C
from devsurvey import segments as S

TRUE_K = 4
SEED = 7


@pytest.fixture(scope="module")
def blobs() -> tuple[np.ndarray, np.ndarray]:
    """Four well-separated Gaussian blobs in 6 dimensions."""
    return make_blobs(
        n_samples=800, centers=TRUE_K, n_features=6, cluster_std=0.8, center_box=(-12, 12), random_state=SEED
    )


# --- algorithms and grid ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(S.FITTERS))
def test_every_algorithm_recovers_planted_blobs(name, blobs):
    X, truth = blobs
    predicted = S.FITTERS[name](X, [TRUE_K], SEED)[TRUE_K].predict(X)
    assert adjusted_rand_score(truth, predicted) > 0.97


def test_grid_and_rule_recover_the_true_k(blobs):
    X, truth = blobs
    result = S.evaluate_grid(X, ks=range(2, 8), n_pairs=4, seed=SEED)
    selection = S.select_k(result.table, min_segments=2)
    assert selection.k == TRUE_K
    labels = result.fitted[selection.algorithm][selection.k].predict(X)
    assert adjusted_rand_score(truth, labels) > 0.97
    assert not selection.used_fallback


def test_only_gaussian_mixture_reports_bic(blobs):
    X, _ = blobs
    table = S.evaluate_grid(X, ks=[3, 4], n_pairs=2, seed=SEED).table
    assert table.loc[table["algorithm"] == "Gaussian mixture", "bic"].notna().all()
    assert table.loc[table["algorithm"] != "Gaussian mixture", "bic"].isna().all()


def test_ward_assigns_unseen_rows_like_a_nearest_centroid_rule(blobs):
    X, truth = blobs
    fitted = S.fit_ward(X[:300], [TRUE_K], SEED)[TRUE_K]
    assert adjusted_rand_score(truth[300:], fitted.predict(X[300:])) > 0.97


# --- stability ----------------------------------------------------------------------------------------------------
def test_stability_is_high_for_real_structure_and_low_for_noise(blobs):
    X, _ = blobs
    noise = np.random.default_rng(SEED).uniform(size=X.shape)
    real = S.stability_by_k(S.fit_kmeans, X, [TRUE_K], n_pairs=6, seed=SEED)[TRUE_K].mean()
    flat = S.stability_by_k(S.fit_kmeans, noise, [TRUE_K + 3], n_pairs=6, seed=SEED)[TRUE_K + 3].mean()
    assert real > 0.97
    assert flat < real - 0.3


def test_best_match_jaccard_is_one_for_identical_partitions_whatever_the_numbering():
    labels = np.repeat([0, 1, 2], 50)
    shuffled_ids = np.array([2, 0, 1])[labels]
    assert S.best_match_jaccard(labels, labels) == pytest.approx(1.0)
    assert S.best_match_jaccard(labels, shuffled_ids) == pytest.approx(1.0)


def test_best_match_jaccard_known_value_and_random_partitions():
    reference = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    other = np.array([0, 0, 0, 1, 1, 1, 1, 1])  # cluster 0: 3 shared of 4 | 3 -> union 4 -> 0.75; cluster 1: 4/5
    np.testing.assert_allclose(S.best_match_jaccard(reference, other), [0.75, 0.8])
    rng = np.random.default_rng(SEED)
    unrelated = S.best_match_jaccard(np.repeat([0, 1, 2, 3], 500), rng.integers(0, 4, 2000))
    assert unrelated.max() < 0.35


def test_segment_jaccards_are_high_for_blobs(blobs):
    X, truth = blobs
    jaccards = S.segment_jaccards(S.fit_kmeans, X, TRUE_K, truth, n_boot=4, seed=SEED)
    assert jaccards.shape == (4, TRUE_K)
    assert jaccards.min() > 0.95


# --- embedding ----------------------------------------------------------------------------------------------------
def test_choose_n_components_hits_target_and_respects_bounds():
    explained = np.array([0.4, 0.2, 0.1, 0.1, 0.05, 0.05, 0.05, 0.05])
    assert S.choose_n_components(explained, target=0.6, lo=1, hi=8) == 2
    assert S.choose_n_components(explained, target=0.99, lo=1, hi=5) == 5  # capped
    assert S.choose_n_components(explained, target=0.3, lo=3, hi=8) == 3  # floored


def test_relabel_by_size_orders_largest_first():
    labels = np.array([2, 2, 2, 0, 1, 1])
    relabelled = S.relabel_by_size(labels)
    assert relabelled.tolist() == [0, 0, 0, 2, 1, 1]
    assert np.bincount(relabelled).tolist() == sorted(np.bincount(labels), reverse=True)


# --- the selection rule ---------------------------------------------------------------------------------------------
def grid_row(algorithm, k, silhouette, stability=0.9, min_share=0.2):
    return {
        "algorithm": algorithm,
        "k": k,
        "silhouette": silhouette,
        "davies_bouldin": 1.0,
        "bic": None,
        "stability_mean": stability,
        "stability_sd": 0.01,
        "min_share": min_share,
    }


def test_select_k_ignores_unstable_tiny_and_too_coarse_options():
    grid = pd.DataFrame(
        [
            grid_row("KMeans", 2, 0.60),  # best silhouette but k below the minimum
            grid_row("KMeans", 4, 0.40, stability=0.5),  # unstable
            grid_row("KMeans", 5, 0.45, min_share=0.01),  # a tiny segment
            grid_row("Ward", 6, 0.30),  # eligible
            grid_row("KMeans", 7, 0.20),  # eligible, worse
        ]
    )
    selection = S.select_k(grid)
    assert (selection.algorithm, selection.k) == ("Ward", 6)
    assert (selection.unconstrained_algorithm, selection.unconstrained_k) == ("KMeans", 2)


def test_select_k_breaks_silhouette_ties_towards_fewer_segments():
    grid = pd.DataFrame([grid_row("KMeans", 4, 0.300), grid_row("KMeans", 6, 0.305), grid_row("KMeans", 8, 0.20)])
    assert S.select_k(grid, tolerance=0.01).k == 4
    assert S.select_k(grid, tolerance=0.001).k == 6


def test_select_k_falls_back_to_most_stable_and_says_so():
    grid = pd.DataFrame([grid_row("KMeans", 4, 0.5, stability=0.4), grid_row("Ward", 5, 0.2, stability=0.7)])
    selection = S.select_k(grid)
    assert selection.used_fallback and (selection.algorithm, selection.k) == ("Ward", 5)
    assert "most stable" in selection.reason


def test_select_k_raises_when_nothing_is_admissible():
    with pytest.raises(ValueError):
        S.select_k(pd.DataFrame([grid_row("KMeans", 2, 0.5)]))


# --- naming and profiling -------------------------------------------------------------------------------------------
def prevalence_frame(rows: dict[str, list[float]], columns: list[tuple[str, str]]) -> tuple[pd.DataFrame, pd.Series]:
    index = pd.MultiIndex.from_tuples(columns, names=S.GROUP_COLUMNS)
    prevalence = pd.DataFrame(rows, index=index).T
    weights = np.array([0.5, 0.3, 0.2])[: len(prevalence)]
    return prevalence, (prevalence.mul(weights, axis=0).sum() / weights.sum())


def test_names_use_the_most_distinctive_feature_once_per_question():
    columns = [
        ("Trust", "trusts if verifiable"),
        ("Trust", "distrusts for most work"),
        ("Usage", "2+ hours/day with AI"),
        ("Usage", "light user"),
        ("Rare", "rare answer"),
    ]
    prevalence, overall = prevalence_frame(
        {
            "S1": [0.80, 0.05, 0.70, 0.10, 0.01],
            "S2": [0.10, 0.70, 0.10, 0.60, 0.02],
            "S3": [0.30, 0.20, 0.30, 0.20, 0.30],  # only the rare answer stands out (+ tiny difference rule)
        },
        columns,
    )
    names = S.name_segments(prevalence, overall)
    assert names["S1"] == "trusts if verifiable · 2+ hours/day with AI"
    assert names["S2"] == "distrusts for most work · light user"
    assert "trusts" not in names["S2"].split(" · ")[1]  # never two answers from the same question


def test_names_are_unique_even_when_leading_features_clash():
    columns = [("A", "heavy use"), ("B", "trusts"), ("C", "uses agents")]
    prevalence, overall = prevalence_frame(
        {"S1": [0.9, 0.6, 0.2], "S2": [0.9, 0.2, 0.6], "S3": [0.1, 0.1, 0.1]}, columns
    )
    names = S.name_segments(prevalence, overall, n_terms=1, max_terms=2)
    assert len(set(names.values())) == 3
    assert names["S1"] != names["S2"]


def test_segment_with_nothing_distinctive_says_so():
    prevalence, overall = prevalence_frame({"S1": [0.5, 0.5], "S2": [0.5, 0.5]}, [("A", "x"), ("B", "y")])
    assert set(S.name_segments(prevalence, overall).values()) == {
        "no distinctive feature (S1)",
        "no distinctive feature (S2)",
    }


def synthetic_survey(n: int = 60) -> pd.DataFrame:
    """A tiny frame with every column that ``profile_indicators`` reads."""
    rng = np.random.default_rng(SEED)
    data: dict[str, object] = {}
    for column, spec in S.QUESTIONS.items():
        data[column] = rng.choice(list(spec.levels), n)
    data["AIUse"] = pd.Series(data["AIUse"]).mask(pd.Series(np.arange(n) < 10))  # first 10 skipped it
    for block, spec in S.BLOCKS.items():
        for atom in spec.atoms:
            data[f"{block}__{atom}"] = rng.integers(0, 2, n).astype(float)
    for column in ("ai_daily", "ai_freq_1", "ai_freq_2", "ai_freq_3", "ai_freq_4", "ai_complex", "knowledge_source_ai"):
        data[column] = rng.integers(1, 6, n).astype(float)
    return pd.DataFrame(data)


def test_profile_indicators_flags_levels_skips_and_binarised_ordinals():
    df = synthetic_survey()
    indicators = S.profile_indicators(df)
    assert set(np.unique(indicators.to_numpy())) <= {0.0, 1.0}
    assert indicators[("Non-response", "skipped org-policy question")].sum() == 10
    heavy = indicators[("Usage intensity", "2+ hours/day with AI")]
    np.testing.assert_array_equal(heavy.to_numpy(), (df["ai_daily"] >= S.HEAVY_DAILY_LEVEL).to_numpy().astype(float))
    one_hot = [c for c in indicators.columns if c[0] == "Trust"]
    assert indicators[one_hot].sum(axis=1).eq(1).all()  # exactly one trust answer per respondent


def test_segment_prevalence_matches_manual_means():
    indicators = pd.DataFrame({("G", "a"): [1.0, 1.0, 0.0, 0.0], ("G", "b"): [0.0, 1.0, 1.0, 1.0]})
    prevalence = S.segment_prevalence(indicators, np.array([0, 0, 1, 1]))
    assert prevalence.loc["S1", ("G", "b")] == 0.5 and prevalence.loc["S2", ("G", "a")] == 0.0


def test_heatmap_rows_prefer_large_gaps_over_rare_answers():
    columns = [("G", "big gap"), ("G", "small gap"), ("G", "rare but extreme")]
    prevalence = pd.DataFrame(
        [[0.8, 0.30, 0.02], [0.2, 0.28, 0.0]], index=["S1", "S2"], columns=pd.MultiIndex.from_tuples(columns)
    )
    overall = pd.Series([0.5, 0.29, 0.01], index=prevalence.columns)
    assert S.select_heatmap_rows(prevalence, overall, n_rows=1) == [("G", "big gap")]


# --- sentiment validation -------------------------------------------------------------------------------------------
def test_cramers_v_is_one_for_perfect_and_near_zero_for_independent_labels():
    labels = np.repeat([0, 1, 2], 400)
    assert S.cramers_v(labels, labels) == pytest.approx(1.0)
    rng = np.random.default_rng(SEED)
    assert S.cramers_v(labels, rng.integers(0, 5, len(labels))) < 0.08


def test_validate_sentiment_finds_a_planted_gap_and_adjusts_p_values():
    rng = np.random.default_rng(SEED)
    labels = np.repeat([0, 1, 2], 600)
    favorable = np.concatenate([rng.random(600) < 0.85, rng.random(600) < 0.55, rng.random(600) < 0.55])
    sentiment = np.where(favorable, rng.integers(4, 6, 1800), rng.integers(1, 4, 1800))
    df = pd.DataFrame({C.TARGET_ORDINAL: sentiment, C.TARGET_BINARY: favorable.astype(float)})
    result = S.validate_sentiment(labels, df)
    table = result.table
    assert table.loc["S1", "favorable"] == pytest.approx(favorable[:600].mean())
    assert (table["ci_lo"] < table["favorable"]).all() and (table["favorable"] < table["ci_hi"]).all()
    assert table.loc["S1", "p_holm"] < 0.001 and table.loc["S1", "gap_vs_rest_pp"] > 20
    assert (table["p_holm"] >= 0).all() and (table["p_holm"] <= 1).all()
    assert result.distribution.sum(axis=1).round(6).eq(1).all()
    assert result.cramers_v[1] < result.cramers_v[0] < result.cramers_v[2]


def test_collapse_top_keeps_frequent_categories_and_folds_the_rest():
    roles = pd.Series(["a"] * 5 + ["b"] * 3 + ["c"] * 2 + ["Other", None])
    collapsed = S.collapse_top(roles, 2)
    assert collapsed.tolist() == ["a"] * 5 + ["b"] * 3 + ["Other / not stated"] * 4


# --- figure wording -----------------------------------------------------------------------------------------------
def test_effect_word_scales_cohen_thresholds_by_degrees_of_freedom():
    # A 2x2 table has df* = 1: V = 0.09 is below Cohen's 0.1 "small" benchmark.
    assert S._effect_word(0.09, 2, 2) == "negligible"
    # A 5-segment table has df* = 4, so the benchmarks halve (0.05 small, 0.15 medium).
    assert S._effect_word(0.09, 5, 7) == "small"
    assert S._effect_word(0.20, 5, 5) == "moderate"
    assert S._effect_word(0.03, 5, 5) == "negligible"


def test_agreement_headline_names_best_and_worst_pair():
    names = ["A", "B", "C"]
    agreement = pd.DataFrame([[1.0, 0.9, 0.5], [0.9, 1.0, 0.6], [0.5, 0.6, 1.0]], index=names, columns=names)
    headline = S._agreement_headline(agreement, 5)
    assert "A and B agree most (ARI 0.90)" in headline
    assert "A and C agree least (ARI 0.50)" in headline
