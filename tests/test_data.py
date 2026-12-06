"""Tests for the cleaning layer: logic on a tiny synthetic table, invariants on the real file."""

import numpy as np
import pandas as pd
import pytest

from devsurvey import config as C
from devsurvey import data as D


def make_raw(**overrides) -> pd.DataFrame:
    """Three respondents, every column present, in the export's string format."""
    base = {
        col: ["NA", "NA", "NA"]
        for col in [
            "Age",
            "Country",
            "CodeMain",
            "Employment",
            "ICorPM",
            "Role",
            "YearsCode",
            "WorkExp",
            "OrgSize",
            "Industry",
            "WorkSetting",
            "JobSat",
            "AISelect",
            "AIFreq_1",
            "AIFreq_2",
            "AIFreq_3",
            "AIFreq_4",
            "AIDaily",
            "AISentiment",
            "AITrust",
            "AIComplex",
            "AIWorkNext",
            "Disruption",
            "AIAvoid",
            "AIToolSwitch",
            "AIUse",
            "AITry",
            "KnowledgeSourceAI",
        ]
    }
    base["ResponseId"] = ["1", "2", "3"]
    base.update(overrides)
    return pd.DataFrame(base)


def test_na_marker_becomes_real_missing():
    df, _ = D.clean(make_raw(Age=["25-34 years old", "NA", "Prefer not to say"]))
    assert df["age"].tolist()[0] == 3
    assert np.isnan(df["age"].tolist()[1])
    assert np.isnan(df["age"].tolist()[2])  # 'Prefer not to say' deliberately stays missing


def test_unmapped_labels_are_reported_not_hidden():
    _, rep = D.clean(make_raw(Age=["25-34 years old", "Prefer not to say", "NA"]))
    assert rep.unmapped_labels["Age"] == ["Prefer not to say"]


def test_sentiment_ordinal_binary_and_not_sure():
    df, rep = D.clean(make_raw(AISentiment=["Very favorable", "Not sure", "Somewhat unfavorable"]))
    assert df[C.TARGET_ORDINAL].tolist()[0] == 5
    assert np.isnan(df[C.TARGET_ORDINAL].tolist()[1])
    assert df[C.TARGET_BINARY].tolist()[0] == 1.0 and df[C.TARGET_BINARY].tolist()[2] == 0.0
    assert rep.sentiment_not_sure == 1
    assert df["answered_sentiment"].tolist() == [1, 1, 1]  # answered, even if 'Not sure'
    assert len(D.modeling_frame(df)) == 2  # but 'Not sure' is not a usable label


def test_impossible_years_are_invalidated_and_flagged():
    raw = make_raw(Age=["25-34 years old"] * 3, YearsCode=["100", "10", "34"], WorkExp=["5", "5", "5"])
    df, rep = D.clean(raw)
    assert np.isnan(df["years_code"][0]) and df["years_code_flagged"][0] == 1  # > MAX_YEARS
    assert df["years_code"][1] == 10 and df["years_code_flagged"][1] == 0
    assert np.isnan(df["years_code"][2]) and df["years_code_flagged"][2] == 1  # older than the person can be
    assert rep.invalid_years_code == 1 and rep.implausible_years_code == 1


def test_multi_select_atoms_are_binary_and_nan_when_not_asked():
    raw = make_raw(Disruption=["Missing context;Outdated APIs", "Missing context", "NA"])
    df, rep = D.clean(raw)
    # support threshold is 1% of answerers, so both atoms appear
    assert set(rep.atoms["Disruption"]) == {"Missing context", "Outdated APIs"}
    assert df["Disruption__missing_context"].tolist()[:2] == [1.0, 1.0]
    assert df["Disruption__outdated_apis"].tolist()[:2] == [1.0, 0.0]
    assert np.isnan(df["Disruption__missing_context"].tolist()[2])  # never saw the question


def test_top_k_collapse_keeps_frequent_and_folds_rare():
    s = pd.Series(["a"] * 5 + ["b"] * 3 + ["c", "d", np.nan])
    out, folded = D._collapse_top_k(s, 2)
    assert set(out.dropna()) == {"a", "b", "Other"}
    assert folded == 2
    assert out.isna().sum() == 1  # missing stays missing, not 'Other'


def test_duplicate_ids_are_dropped_and_counted():
    raw = make_raw()
    raw.loc[2, "ResponseId"] = "1"
    df, rep = D.clean(raw)
    assert rep.duplicate_ids == 1 and len(df) == 2


def test_slug_is_stable_and_safe():
    assert D.slug("Plausible but wrong code") == "plausible_but_wrong_code"
    assert D.slug("Inspect tests/security implications") == "inspect_tests_security_implications"


# --- real file -------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def real():
    if not C.RAW_CSV.exists():
        pytest.skip("raw survey file not present")
    raw = D.load_raw()
    df, rep = D.clean(raw)
    return raw, df, rep


def test_real_shape_and_ids(real):
    raw, df, rep = real
    assert raw.shape == (30903, 29)
    assert df[C.ID_COL].is_unique and len(df) == 30903 - rep.duplicate_ids


def test_real_known_counts(real):
    _, df, rep = real
    # Counts verified by hand against the raw file's value counts.
    assert rep.n_sentiment_answered == 14428
    assert rep.sentiment_not_sure == 170
    assert int(df[C.TARGET_ORDINAL].notna().sum()) == 14428 - 170


def test_real_sentiment_only_exists_inside_the_ai_branch(real):
    _, df, _ = real
    assert df.loc[df["answered_sentiment"] == 1, "in_ai_branch"].min() == 1


def test_real_no_unexpected_unmapped_labels(real):
    _, _, rep = real
    # Deliberate decisions: these labels are not points on their scale, so they stay missing in the ordinal encoding.
    allowed = {
        "Age": {"Prefer not to say"},
        "OrgSize": {"I don’t know"},
        "AIComplex": {"I don't use AI tools for complex tasks / I don't know"},
    }
    for col, labels in rep.unmapped_labels.items():
        assert set(labels) <= allowed.get(col, set()), f"{col} has unmapped labels: {labels}"
