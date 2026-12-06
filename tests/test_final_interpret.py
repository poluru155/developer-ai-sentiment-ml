"""Tests for the final-evaluation and interpretation helpers (pure logic; the heavy stages are run by the CLI)."""

import numpy as np
import pandas as pd

from devsurvey import config as C
from devsurvey import final as FN
from devsurvey import interpret as IN


def test_best_threshold_separates_two_clean_clusters():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(500), np.ones(500)].astype(int)
    p = np.r_[rng.uniform(0.0, 0.45, 500), rng.uniform(0.55, 1.0, 500)]
    assert 0.4 < FN.best_threshold(y, p) < 0.6


def test_net_benefit_known_values():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.2, 0.1])
    nb = FN.net_benefit(y, p, np.array([0.5]))
    assert nb[0] == 0.5  # two true positives out of four, no false positives
    treat_all = y.mean() - (1 - y.mean()) * 0.5 / 0.5
    assert treat_all == 0.0  # treating everyone is worth nothing at a 50% threshold with 50% prevalence


def test_net_benefit_penalises_false_positives_more_at_high_thresholds():
    y = np.array([1, 0, 0, 0])
    p = np.array([0.9, 0.9, 0.1, 0.1])  # one TP, one FP
    low, high = FN.net_benefit(y, p, np.array([0.1, 0.8]))
    assert low > high


def test_subgroup_table_respects_minimum_size_and_reports_calibration_gap():
    rng = np.random.default_rng(1)
    n = 600
    test = pd.DataFrame(
        {"group": rng.choice(["big", "tiny"], n, p=[0.97, 0.03]), C.TARGET_BINARY: rng.integers(0, 2, n)}
    )
    p = np.clip(test[C.TARGET_BINARY] * 0.3 + rng.uniform(0.2, 0.5, n), 0, 1).to_numpy()
    table = FN.subgroup_table(test, p, "group")
    assert list(table["level"]) == ["big"]  # the tiny group is below MIN_SUBGROUP
    row = table.iloc[0]
    assert row["lo"] <= row["auc"] <= row["hi"]
    assert (
        abs(
            row["calibration_gap"]
            - (p[test["group"] == "big"].mean() - test.loc[test["group"] == "big", C.TARGET_BINARY].mean())
        )
        < 1e-9
    )


def test_pretty_names_cover_atoms_and_known_columns():
    assert IN.pretty("AITrust") == "How much they trust AI output"
    assert IN.pretty("Disruption__plausible_but_wrong_code") == "Pain point: plausible but wrong code"
    assert IN.pretty("AIWorkNext__run_it_locally") == "Verifies by: run it locally"
    assert IN.pretty("unknown_column") == "unknown_column"


def test_shap_is_additive_for_a_simple_booster():
    """SHAP values plus the base value must reproduce the model output (the defining Shapley property)."""
    import lightgbm as lgb
    import shap

    rng = np.random.default_rng(2)
    X = pd.DataFrame({"a": rng.normal(size=400), "b": rng.normal(size=400)})
    y = (X["a"] + 0.5 * X["b"] + rng.normal(0, 0.3, 400) > 0).astype(int)
    model = lgb.LGBMClassifier(n_estimators=30, verbose=-1, random_state=0).fit(X, y)
    explainer = shap.TreeExplainer(model)
    values = np.asarray(explainer.shap_values(X))
    if values.ndim == 3:
        values = values[:, :, 1]
    raw = model.predict(X, raw_score=True)
    base = float(np.ravel(explainer.expected_value)[-1])
    assert np.allclose(values.sum(axis=1) + base, raw, atol=1e-4)


def test_permutation_importance_keeps_dtypes_for_mixed_groups():
    """Shuffling a family of mixed numeric/categorical columns must not turn numerics into object dtype."""

    class Probe:
        """Fails loudly if any numeric column arrives as object, as LightGBM would."""

        def predict_proba(self, X):
            assert X["num"].dtype.kind == "f" and str(X["cat"].dtype) == "category"
            p = 1 / (1 + np.exp(-X["num"].to_numpy()))
            return np.c_[1 - p, p]

    rng = np.random.default_rng(3)
    n = 80
    test = pd.DataFrame(
        {
            "num": rng.normal(size=n),
            "cat": pd.Categorical(rng.choice(["a", "b"], n)),
            C.TARGET_BINARY: rng.integers(0, 2, n),
        }
    )
    single, grouped = FN.permutation_importance(Probe(), test, ["num", "cat"], {"fam": ["num", "cat"]}, seed=0)
    assert set(single) == {"num", "cat"} and set(grouped) == {"fam"}
