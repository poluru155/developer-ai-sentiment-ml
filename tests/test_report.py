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


def test_paper_and_deck_quote_computed_numbers_and_keep_slide_count_in_step(facts):
    from devsurvey import paper as PP

    tables = PP.build_tables()
    paper = PP.paper_html(facts, tables)
    deck = PP.deck_html(facts, tables)  # asserts internally that the declared slide total matches the slides built
    assert deck.count('class="slide') == 17
    for page in (paper, deck):
        assert f"{facts.auc:.2f}" in page or f"{facts.auc:.3f}" in page
        assert R.pct(facts.ipw_share) in page
    for model in PP.PROS_CONS:
        assert model in tables.proscons
    assert "n/a" not in tables.zoo  # every model has a Holm p-value against the best, in either direction
    assert "{" not in paper.split("</style>")[1].replace(
        "{f.", ""
    )  # no unformatted template fields leaked into the text


def test_report_puts_the_repo_link_in_the_header_before_the_first_section(facts):
    page = R.report_html(facts)
    assert page.index(R.REPO_URL) < page.index("<main")
    assert 'class="repo"' in page.split("<main")[0]


def test_latex_cleaning_gives_real_captions_and_wrapped_tables_and_anonymises():
    from devsurvey import latex as LX

    html = (
        '<style></style><h1>T</h1><div class="meta">m</div><div class="abstract"><b>Abstract.</b> A 95% CI.</div>'
        "<table><thead><tr><th>A</th><th>B</th></tr></thead>"
        "<tbody><tr><td>x</td><td>a long cell value here</td></tr></tbody></table>"
        '<p class="cap">Table 1. Caption text.</p>'
        '<figure><img src="../figures/f.png"><figcaption>Figure 1. Fig text.</figcaption></figure>'
    )
    cleaned = LX.clean_html(html)
    assert "<caption>Caption text.</caption>" in cleaned and "<colgroup>" in cleaned
    assert "Figure 1." not in cleaned and "<h1>" not in cleaned
    fixed = LX._fix_tex("\\begin{document}\n\\maketitle\n", "A 95% CI & more_text")
    assert "95\\% CI \\& more\\_text" in fixed  # a bare % would comment out the rest of the abstract line
    hidden = LX.anonymise(
        "see github.com/poluru155/developer-ai-sentiment-ml and https://poluru155.github.io/x/ doi 10.5281/zenodo.123"
    )
    assert "poluru155" not in hidden and "zenodo" not in hidden


def test_report_has_social_preview_tags_pointing_at_the_cover_image(facts):
    page = R.report_html(facts)
    assert 'property="og:image"' in page and "cover.png" in page
    assert 'name="twitter:card"' not in page or 'content="summary_large_image"' in page


def test_acm_variant_is_anonymous_and_has_no_longtable():
    from devsurvey import latex as LX

    if not LX.PAPER_HTML.exists():
        pytest.skip("paper HTML not built")
    tex = LX.build_acm().read_text(encoding="utf-8")
    assert "sigconf,review,anonymous" in tex
    assert "longtable" not in tex
    for needle in ("poluru155", "Chandra", "zenodo.2", "gmail"):
        assert needle not in tex
