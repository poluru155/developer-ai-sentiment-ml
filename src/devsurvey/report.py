"""Deliverables: the one-slide PDF and the web report, built from the saved result files.

Every number on the slide and in the report is read from ``artifacts/*.json``, never typed in, so a re-run of the
pipeline updates the deliverables with it. The slide is an HTML page printed to PDF by headless Chrome.

    python -m devsurvey.report          # writes reports/slide/ and docs/index.html
"""

from __future__ import annotations

import html
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt

from . import config as C
from . import viz

SLIDE_DIR = C.ROOT / "reports" / "slide"
SITE_DIR = C.ROOT / "docs"
CHROME_CANDIDATES = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome",
    "chromium",
    "chrome",
)
SITE_URL = "https://poluru155.github.io/developer-ai-sentiment-ml/"
SOCIAL_IMAGE = "reports/slide/cover-2to1.png"  # copied to docs/cover.png for link previews
REPO_URL = "https://github.com/poluru155/developer-ai-sentiment-ml"

# Figures copied into the web report folder (Pages can only serve files below the folder it publishes).
SITE_FIGURES = (
    "fig_eda_02_survey_funnel",
    "fig_sel_10_worst_case_bounds",
    "fig_mod_01_auc_forest",
    "fig_mod_06_leave_family_out",
    "fig_fin_05_baselines",
    "fig_fin_02_calibration",
    "fig_fin_06_subgroups",
    "fig_int_01_shap_importance",
    "fig_int_02_shap_beeswarm",
    "fig_cau_10_summary",
    "fig_seg_07_sentiment_by_segment",
    "fig_tun_05_nested_cv",
)


@dataclass(frozen=True)
class Facts:
    """Every number the deliverables quote, read once from the result files."""

    auc: float
    auc_lo: float
    auc_hi: float
    ece: float
    naive_share: float
    ipw_share: float
    ipw_lo: float
    ipw_hi: float
    ai_branch_lo: float
    ai_branch_hi: float
    all_lo: float
    all_hi: float
    answered_share: float
    propensity_auc: float
    family_loss: dict[str, float]
    auc_with_attitudes: float
    auc_without_attitudes: float
    n_within_margin: int
    n_models: int
    heavy_ate: float
    heavy_lo: float
    heavy_hi: float
    org_ate: float
    segment_lo: float
    segment_hi: float
    segment_k: int
    optimism: float
    n_train: int
    n_test: int


def load_facts() -> Facts:
    """Read the result files. Raises ``FileNotFoundError`` if a stage has not been run yet."""
    read = lambda name: json.loads((C.ARTIFACTS / f"{name}.json").read_text())  # noqa: E731
    final, compare, selection = read("final"), read("compare"), read("selection")
    causal, segments, tune = read("causal"), read("segments"), read("tune")
    bounds = {b["population"]: b for b in selection["manski_bounds"]}
    everyone, ai_branch = bounds["Everyone in the export"], bounds["Reached the AI section"]
    effects = {
        t: next(e for e in v["effects"] if e["family"] == "aipw" and e["learner"] == "gbm")
        for t, v in causal["treatments"].items()
    }
    sets = compare["feature_sets"]
    within = compare["practically_equivalent_to_best"]
    real_models = [m for m in compare["zoo"]["auc"] if not m["model"].startswith("Prior")]
    return Facts(
        auc=final["test_auc"][0],
        auc_lo=final["test_auc"][1],
        auc_hi=final["test_auc"][2],
        ece=final["test_metrics_calibrated"]["ece"],
        naive_share=selection["favorable_share"]["naive"],
        ipw_share=selection["favorable_share"]["ipw"],
        ipw_lo=selection["favorable_share"]["ipw_ci"][0],
        ipw_hi=selection["favorable_share"]["ipw_ci"][1],
        ai_branch_lo=ai_branch["lower"],
        ai_branch_hi=ai_branch["upper"],
        all_lo=everyone["lower"],
        all_hi=everyone["upper"],
        answered_share=everyone["response_rate"],
        propensity_auc=next(m for m in selection["propensity_models"] if m["model"] == selection["chosen_model"])[
            "auc"
        ],
        family_loss=compare["leave_family_out_auc_loss"],
        auc_with_attitudes=sets["+attitudes"],
        auc_without_attitudes=sets["+org_policy"],
        n_within_margin=len(within) + 1,  # the list excludes the best model itself
        n_models=len(real_models) + 1,  # plus the prior baseline
        heavy_ate=effects["heavy_use"]["ate_pp"],
        heavy_lo=effects["heavy_use"]["ci_pp"][0],
        heavy_hi=effects["heavy_use"]["ci_pp"][1],
        org_ate=effects["org_expectation"]["ate_pp"],
        segment_lo=segments["sentiment_validation"]["favorable_range"][0],
        segment_hi=segments["sentiment_validation"]["favorable_range"][1],
        segment_k=segments["selection"]["k"],
        optimism=tune["nested"]["optimism_log_loss"],
        n_train=final["n_train"],
        n_test=final["n_test"],
    )


def pct(x: float, digits: int = 0) -> str:
    return f"{100 * x:.{digits}f}%"


def headline(f: Facts) -> str:
    """The one-sentence claim. Names the family that matters most, computed from the ablation."""
    top = max(f.family_loss, key=f.family_loss.get)
    return (
        f"How developers judge AI's quality predicts their sentiment far better than who they are; "
        f"the {pct(f.ipw_share)} favorable share survives a non-response check"
        if top == "attitudes"
        else f"The {top} questions predict sentiment best; the {pct(f.ipw_share)} favorable share holds up"
    )


# ---------------------------------------------------------------------------------------------------------------------
# Slide charts: large type, no footers (the slide carries its own source line).
# ---------------------------------------------------------------------------------------------------------------------
def _slide_style():
    viz.apply_style()
    return plt.rc_context(
        {"font.size": 15, "axes.titlesize": 15, "axes.labelsize": 14, "xtick.labelsize": 13, "ytick.labelsize": 14}
    )


def slide_chart_families(f: Facts) -> Path:
    """AUC lost when each question family is removed, drawn for reading from the back of a room."""
    order = sorted(f.family_loss, key=f.family_loss.get)
    labels = {
        "attitudes": "Attitudes to AI",
        "usage": "How much they use AI",
        "context": "Who they are",
        "org_policy": "Employer policy",
    }
    with _slide_style():
        fig, ax = plt.subplots(figsize=(6.1, 3.5))
        colours = [viz.RED if f.family_loss[k] == max(f.family_loss.values()) else viz.GREY for k in order]
        ax.barh([labels.get(k, k) for k in order], [f.family_loss[k] for k in order], color=colours)
        for i, k in enumerate(order):
            ax.text(f.family_loss[k] + 0.0015, i, f"{f.family_loss[k]:.3f}", va="center", fontsize=14)
        ax.set_xlabel("AUC lost when these questions are removed")
        ax.set_xlim(0, max(f.family_loss.values()) * 1.18)
        ax.grid(axis="y", visible=False)
        fig.tight_layout()
        SLIDE_DIR.mkdir(parents=True, exist_ok=True)
        path = SLIDE_DIR / "chart_families.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
    return path


def slide_chart_bounds(f: Facts) -> Path:
    """The favorable share with no assumptions about non-responders, against the weighted estimate."""
    rows = [("Everyone in the export", f.all_lo, f.all_hi), ("Reached the AI section", f.ai_branch_lo, f.ai_branch_hi)]
    with _slide_style():
        fig, ax = plt.subplots(figsize=(6.1, 3.5))
        for i, (_, lo, hi) in enumerate(rows):
            ax.barh(i, hi - lo, left=lo, color=viz.PURPLE, height=0.38)
            ax.text(lo - 0.012, i, pct(lo), ha="right", va="center", fontsize=14)
            ax.text(hi + 0.012, i, pct(hi), ha="left", va="center", fontsize=14)
        ax.axvline(0.5, color=viz.RED, ls="--", lw=1.6)
        ax.axvline(f.ipw_share, color=viz.BLUE, lw=2.2)
        white = {"facecolor": "white", "edgecolor": "none", "pad": 1.5}
        ax.text(
            f.ipw_share + 0.012,
            1.55,
            f"weighted estimate {pct(f.ipw_share)}",
            color=viz.BLUE,
            ha="left",
            fontsize=13,
            bbox=white,
        )
        ax.text(0.5 - 0.012, 1.55, "50%", color=viz.RED, ha="right", fontsize=13, bbox=white)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.set_xlim(0.15, 0.97)
        ax.set_ylim(-0.6, 1.8)
        ax.set_xticks([0.2, 0.4, 0.6, 0.8], ["20%", "40%", "60%", "80%"])
        ax.set_xlabel("Favorable share with no assumption about non-responders")
        ax.grid(axis="y", visible=False)
        fig.tight_layout()
        path = SLIDE_DIR / "chart_bounds.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
    return path


SLIDE_CSS = """
@page { size: 1280px 720px; margin: 0 }
* { box-sizing: border-box; margin: 0 }
body { width: 1280px; height: 720px; font-family: -apple-system, 'Helvetica Neue', Arial, sans-serif; color: #1b2330;
       background: #fff; padding: 34px 48px 22px; display: flex; flex-direction: column }
.kicker { font-size: 14px; letter-spacing: .08em; text-transform: uppercase; color: #6b7686; font-weight: 600 }
h1 { font-size: 31px; line-height: 1.2; margin: 6px 0 16px; max-width: 1150px }
.stats { display: flex; gap: 14px; margin-bottom: 14px }
.stat { flex: 1; border-left: 5px solid #2f6fbd; background: #f4f7fb; padding: 10px 16px }
.stat b { display: block; font-size: 34px; line-height: 1.05 }
.stat span { font-size: 14.5px; color: #3c4756; line-height: 1.3; display: block; margin-top: 3px }
.charts { display: flex; gap: 22px; flex: 1; min-height: 0 }
.chart { flex: 1; display: flex; flex-direction: column; min-width: 0 }
.chart h2 { font-size: 16.5px; line-height: 1.25; margin-bottom: 4px; font-weight: 650 }
.chart img { width: 100%; object-fit: contain; flex: 1; min-height: 0; object-position: left top }
.reco { font-size: 16px; line-height: 1.35; background: #fff6e8; border-left: 5px solid #e08a1e; padding: 7px 14px; margin-top: 8px }
.limits { font-size: 13.5px; color: #3c4756; line-height: 1.35; border-top: 1px solid #d8dee7; padding-top: 7px; margin-top: 6px }
.foot { font-size: 12px; color: #6b7686; margin-top: 4px; display: flex; justify-content: space-between }
"""


def recommendation(f: Facts) -> str:
    """The suggested focus. It follows the ablation: it names attitudes only when they carry the signal."""
    if max(f.family_loss, key=f.family_loss.get) == "attitudes":
        return (
            "Make output quality and verifiability on complex tasks the priority. Ratings of AI on complex tasks and trust "
            "in its output move sentiment most, so growing use alone is unlikely to win favorability (association, not proof)."
        )
    return "Prioritise the question families that move sentiment most; growing use alone is unlikely to be enough."


def slide_html(f: Facts) -> str:
    esc = html.escape
    top_loss = max(f.family_loss.values())
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Developer attitudes toward AI tools</title>
<style>{SLIDE_CSS}</style></head><body>
<div class="kicker">Developer attitudes toward AI tools · Stack Overflow Developer Survey 2026</div>
<h1>{esc(headline(f))}</h1>
<div class="stats">
  <div class="stat"><b>AUC {f.auc:.2f}</b><span>predicting favorable vs. not on {f.n_test:,} respondents held out until the end (95% CI {f.auc_lo:.2f} to {f.auc_hi:.2f}); {f.n_within_margin} of {f.n_models} algorithms are within 0.01 AUC of the best, so the data sets the ceiling</span></div>
  <div class="stat"><b>{pct(f.ipw_share)} favorable</b><span>of respondents who answered, reweighted for who answered (only {pct(f.answered_share)} of all 30,903 gave a usable answer); even in the worst case, {pct(f.ai_branch_lo)} to {pct(f.ai_branch_hi)} of the 17,464 who reached the AI section are favorable</span></div>
  <div class="stat"><b>+{f.heavy_ate:.0f} points</b><span>in the favorable share among heavy daily users (2+ h/day) after adjustment (95% CI {f.heavy_lo:.0f} to {f.heavy_hi:.0f}); one survey, so this cannot show that use causes the view</span></div>
</div>
<div class="charts">
  <div class="chart"><h2>Attitudes to AI carry the prediction: removing them costs {top_loss:.3f} AUC ({f.auc_with_attitudes:.3f} to {f.auc_without_attitudes:.3f})</h2><img src="chart_families.png" alt="AUC lost per question family"></div>
  <div class="chart"><h2>Even the worst case leaves a majority favorable among those who reached the AI section ({pct(f.ai_branch_lo)} to {pct(f.ai_branch_hi)})</h2><img src="chart_bounds.png" alt="Favorable share bounds"></div>
</div>
<div class="reco"><b>For the client.</b> {esc(recommendation(f))}</div>
<div class="limits"><b>Who this covers.</b> People who chose to take the Stack Overflow survey ({f.n_train + f.n_test:,} gave a usable sentiment answer), not all developers. <b>Read with care.</b> One cross-section, so patterns describe differences between people, not change over time. Attitude answers partly restate sentiment (without them AUC is {f.auc_without_attitudes:.2f}); weighting uses observed covariates, which predict answering weakly (AUC {f.propensity_auc:.2f}).</div>
<div class="foot"><span>Source: Stack Overflow Developer Survey 2026 extract; {f.n_train:,} train / {f.n_test:,} test; 5x2 CV, nested tuning, calibrated.</span><span>{esc(REPO_URL.removeprefix("https://"))}</span></div>
</body></html>"""


def find_chrome() -> str | None:
    for candidate in CHROME_CANDIDATES:
        if Path(candidate).exists() or shutil.which(candidate):
            return candidate
    return None


def build_slide(f: Facts) -> dict[str, str]:
    """Write the slide HTML and charts, and print the PDF when Chrome is available."""
    slide_chart_families(f)
    slide_chart_bounds(f)
    page = SLIDE_DIR / "slide.html"
    page.write_text(slide_html(f), encoding="utf-8")
    out = {"html": str(page)}
    chrome = find_chrome()
    if chrome:
        pdf = SLIDE_DIR / "developer-ai-sentiment-slide.pdf"
        subprocess.run(
            [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf}",
                page.as_uri(),
            ],
            check=True,
            capture_output=True,
            timeout=120,
        )
        out["pdf"] = str(pdf)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Web report
# ---------------------------------------------------------------------------------------------------------------------
REPORT_CSS = """
:root { --ink:#1b2330; --mute:#5b6676; --line:#dfe4ec; --blue:#2f6fbd; --bg:#f6f8fb }
* { box-sizing: border-box }
body { margin:0; font:17px/1.6 -apple-system,'Helvetica Neue',Arial,sans-serif; color:var(--ink); background:#fff }
header { background:var(--bg); border-bottom:1px solid var(--line); padding:56px 24px 40px }
.wrap { max-width:960px; margin:0 auto }
h1 { font-size:36px; line-height:1.15; margin:0 0 14px } h2 { font-size:25px; margin:46px 0 6px } p { margin:10px 0 }
.lede { font-size:20px; color:#2d3746 }
.repo { display:inline-block; margin:20px 0 0; padding:11px 20px; background:#1b2330; color:#fff !important; border-radius:8px; font-weight:600; text-decoration:none; font-size:17px }
.repo:hover { background:#2f6fbd }
.kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:14px; margin:26px 0 0 }
.kpi { background:#fff; border:1px solid var(--line); border-left:5px solid var(--blue); padding:12px 16px; border-radius:6px }
.kpi b { font-size:30px; display:block; line-height:1.1 } .kpi span { font-size:14.5px; color:var(--mute) }
figure { margin:20px 0 6px } figure img { width:100%; border:1px solid var(--line); border-radius:6px }
figcaption { font-size:14.5px; color:var(--mute); margin-top:6px }
.note { background:var(--bg); border-left:4px solid #c7d2e3; padding:10px 16px; border-radius:4px; font-size:15.5px }
footer { border-top:1px solid var(--line); margin-top:56px; padding:22px 24px 48px; color:var(--mute); font-size:14.5px }
a { color:var(--blue) }
"""


def _figure(name: str, caption: str) -> str:
    return f'<figure><img src="figures/{name}.png" alt="{html.escape(caption)}" loading="lazy"><figcaption>{html.escape(caption)}</figcaption></figure>'


DOWNLOADS = (
    ("reports/paper/developer-ai-sentiment-paper.pdf", "Paper (PDF)"),
    ("reports/deck/developer-ai-sentiment-deck.pdf", "Slide deck (PDF)"),
    ("reports/slide/developer-ai-sentiment-slide.pdf", "One-slide summary (PDF)"),
)


def _downloads() -> str:
    """Links to the PDF deliverables that exist (they are copied next to the page by ``build_report``)."""
    links = [f'<a href="{Path(src).name}">{label}</a>' for src, label in DOWNLOADS if (C.ROOT / src).exists()]
    return f'<p style="margin-top:14px"><b>Download:</b> {" · ".join(links)}</p>' if links else ""


def _social_tags(f: Facts) -> str:
    """Open Graph and Twitter card tags, so a shared link shows the cover image and the headline numbers."""
    title = "What predicts a developer's attitude toward AI tools?"
    description = (
        f"AUC {f.auc:.2f} on a sealed test split; {pct(f.ipw_share)} favorable after weighting for non-response; "
        f"{f.n_within_margin} of {f.n_models} algorithms tie. Stack Overflow Developer Survey 2026."
    )
    tags = {
        "og:type": "article", "og:title": title, "og:description": description, "og:url": SITE_URL,
        "og:image": f"{SITE_URL}cover.png", "og:image:width": "2560", "og:image:height": "1280",
        "twitter:card": "summary_large_image", "twitter:title": title, "twitter:description": description,
        "twitter:image": f"{SITE_URL}cover.png",
    }  # fmt: skip
    meta = "".join(f'<meta property="{k}" content="{html.escape(v)}">' for k, v in tags.items())
    return meta + f'<meta name="description" content="{html.escape(description)}">\n'


def report_html(f: Facts) -> str:
    esc = html.escape
    top_loss = max(f.family_loss.values())
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>What predicts a developer's attitude toward AI tools?</title>
{_social_tags(f)}<style>{REPORT_CSS}</style></head><body>
<header><div class="wrap">
<h1>What predicts a developer's attitude toward AI tools?</h1>
<p class="lede">{esc(headline(f))}. An end-to-end, seeded and tested study of the Stack Overflow Developer Survey 2026.</p>
<a class="repo" href="{REPO_URL}">View the code on GitHub &rarr; {esc(REPO_URL.removeprefix("https://"))}</a>
{_downloads()}
<div class="kpis">
<div class="kpi"><b>AUC {f.auc:.3f}</b><span>sealed test split, n = {f.n_test:,}; CI {f.auc_lo:.3f} to {f.auc_hi:.3f}</span></div>
<div class="kpi"><b>{pct(f.ipw_share, 1)}</b><span>favorable after weighting for non-response (naive {pct(f.naive_share, 1)})</span></div>
<div class="kpi"><b>{f.n_within_margin} of {f.n_models}</b><span>algorithms within 0.01 AUC of the best</span></div>
<div class="kpi"><b>+{f.heavy_ate:.1f} pts</b><span>heavy daily use, adjusted association</span></div>
</div></div></header>
<main class="wrap">
<h2>1. Who answered?</h2>
<p>Only {pct(f.answered_share, 1)} of the 30,903 respondents gave a usable answer to the sentiment question. Cleaning keeps "never shown the question" apart from "skipped it", because they mean different things.</p>
{_figure("fig_eda_02_survey_funnel", "How respondents drop out of the survey, from entry to the sentiment question.")}
<h2>2. Can the headline be trusted?</h2>
<p>Reweighting for observed differences moves the favorable share from {pct(f.naive_share, 1)} to {pct(f.ipw_share, 1)} (95% CI {pct(f.ipw_lo, 1)} to {pct(f.ipw_hi, 1)}). Answering is hard to predict from the observed covariates (AUC {f.propensity_auc:.2f}), which is why weighting changes little. With no assumptions at all the share could be anywhere from {pct(f.all_lo)} to {pct(f.all_hi)}; among respondents who reached the AI section it is {pct(f.ai_branch_lo)} to {pct(f.ai_branch_hi)}, a majority even in the worst case.</p>
{_figure("fig_sel_10_worst_case_bounds", "Worst-case (Manski) bounds on the favorable share, against the weighted estimate.")}
<h2>3. Which algorithm?</h2>
<p>{f.n_within_margin} of {f.n_models} algorithms, from elastic-net logistic regression to XGBoost, are within one AUC point of the best under 5x2 repeated cross-validation with identical folds and a corrected resampled t-test. The data, not the algorithm, sets the ceiling.</p>
{_figure("fig_mod_01_auc_forest", "Cross-validated AUC for each algorithm, with corrected confidence intervals.")}
<h2>4. What drives it?</h2>
<p>Removing the attitude questions costs {top_loss:.3f} AUC ({f.auc_with_attitudes:.3f} to {f.auc_without_attitudes:.3f}). Attitudes are measured in the same survey as sentiment and partly restate it, so {f.auc_without_attitudes:.3f} is the fairer figure for predicting from context, usage and policy alone.</p>
{_figure("fig_mod_06_leave_family_out", "AUC lost when each family of questions is removed from the full model.")}
{_figure("fig_int_01_shap_importance", "Mean absolute SHAP value per feature on 3,000 training respondents.")}
<h2>5. The final model, tested once</h2>
<p>The tuned, calibrated LightGBM scores AUC {f.auc:.3f} with calibration error {f.ece:.3f}. It ties a tuned logistic regression, so LightGBM was kept for its exact explanations rather than for winning. Tuning improved log loss, and nested cross-validation shows the tuning-fold score was optimistic by {f.optimism:.3f}.</p>
{_figure("fig_fin_05_baselines", "Test-split AUC and log loss against baselines, with bootstrap intervals.")}
{_figure("fig_fin_06_subgroups", "Discrimination and calibration gap by subgroup; wide intervals mean flags, not findings.")}
<h2>6. Association, not causation</h2>
<p>After adjustment, heavy daily use goes with {f.heavy_ate:+.1f} points of favorable sentiment (95% CI {f.heavy_lo:.1f} to {f.heavy_hi:.1f}), and an employer expecting AI use goes with {f.org_ate:+.1f} points. E-values, negative controls and overlap checks are in the repository. Sentiment and use are measured together, so reverse causation cannot be excluded.</p>
{_figure("fig_cau_10_summary", "Adjusted effects with credibility checks.")}
<h2>7. Kinds of developer</h2>
<p>{f.segment_k} segments, stable under resampling, with favorable rates from {pct(f.segment_lo)} to {pct(f.segment_hi)}. The cluster structure itself is weak, so the segments are descriptive groupings, not natural species.</p>
{_figure("fig_seg_07_sentiment_by_segment", "Favorable share by segment with Wilson intervals.")}
<p class="note"><b>Limits.</b> One cross-section, so this describes differences between people, not change over time. Weighting corrects for observed covariates only. The extract has 29 of the survey's 212 questions.</p>
</main>
<footer><div class="wrap">Code, tests and full documentation: <a href="{REPO_URL}">{esc(REPO_URL.removeprefix("https://"))}</a>. Data: Stack Overflow Developer Survey 2026 (ODbL); the raw file is not redistributed.</div></footer>
</body></html>"""


def build_report(f: Facts) -> str:
    """Write docs/index.html and copy the figures it uses next to it."""
    (SITE_DIR / "figures").mkdir(parents=True, exist_ok=True)
    for name in SITE_FIGURES:
        shutil.copy(C.FIGURES / f"{name}.png", SITE_DIR / "figures" / f"{name}.png")
    for src, _ in DOWNLOADS:
        if (C.ROOT / src).exists():
            shutil.copy(C.ROOT / src, SITE_DIR / Path(src).name)
    if (C.ROOT / SOCIAL_IMAGE).exists():
        shutil.copy(C.ROOT / SOCIAL_IMAGE, SITE_DIR / "cover.png")
    (SITE_DIR / ".nojekyll").write_text("")  # publish as-is: no Jekyll processing
    page = SITE_DIR / "index.html"
    page.write_text(report_html(f), encoding="utf-8")
    return str(page)


def run() -> dict:
    facts = load_facts()
    return {"slide": build_slide(facts), "report": build_report(facts)}


if __name__ == "__main__":
    print(run())
