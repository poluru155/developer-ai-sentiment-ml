"""Tests for the deliverable builders: facts come from the result files, and the HTML quotes them."""

import pytest

from devsurvey import config as C
from devsurvey import report as R


@pytest.fixture(scope="module")
def facts():
    if not (C.ARTIFACTS / "final.json").exists():
        pytest.skip("result files not present; run the pipeline first")
    return R.load_facts()


def test_pct_formats_shares():
    assert R.pct(0.6277) == "63%"
    assert R.pct(0.6277, 1) == "62.8%"


def test_facts_are_internally_consistent(facts):
    assert facts.auc_lo < facts.auc < facts.auc_hi
    assert facts.all_lo < facts.ai_branch_lo < facts.ai_branch_hi < facts.all_hi
    assert facts.auc_without_attitudes < facts.auc_with_attitudes
    assert 0 < facts.n_within_margin <= facts.n_models


def test_headline_names_attitudes_only_when_the_ablation_says_so(facts):
    top = max(facts.family_loss, key=facts.family_loss.get)
    assert ("judge AI's quality" in R.headline(facts)) == (top == "attitudes")


def test_slide_and_report_quote_the_computed_numbers(facts):
    slide = R.slide_html(facts)
    report = R.report_html(facts)
    for page in (slide, report):
        assert f"{facts.auc:.2f}" in page or f"{facts.auc:.3f}" in page
        assert R.pct(facts.ipw_share) in page
    assert f"{max(facts.family_loss.values()):.3f}" in report
    assert "Limits" in report and "Read with care" in slide


def test_every_site_figure_exists():
    missing = [n for n in R.SITE_FIGURES if not (C.FIGURES / f"{n}.png").exists()]
    assert not missing
