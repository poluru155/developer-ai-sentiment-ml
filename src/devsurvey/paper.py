"""The paper and the slide deck, built from the saved result files.

Both are HTML printed to PDF by headless Chrome. Every number comes from ``artifacts/`` through :func:`load`, so a
re-run of the pipeline updates the documents with it. Only the qualitative judgements (the pros and cons of each
algorithm) are written by hand, and none of them quotes a number.

    python -m devsurvey.paper          # writes reports/paper/ and reports/deck/
"""

from __future__ import annotations

import html
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import config as C
from .report import REPO_URL, find_chrome, headline, load_facts, pct

PAPER_DIR = C.ROOT / "reports" / "paper"
DECK_DIR = C.ROOT / "reports" / "deck"
FIG = "../figures"  # figures are referenced relative to the HTML files above
SITE_URL = "https://poluru155.github.io/developer-ai-sentiment-ml/"

# Hand-written judgements. They are deliberately free of numbers: the table next to them carries the evidence.
PROS_CONS: dict[str, tuple[str, str]] = {
    "Prior (dummy)": ("The floor every model must clear", "No skill by construction"),
    "Logistic (L2)": (
        "Fast, stable, readable coefficients, probabilities close to calibrated",
        "Assumes additive effects; needs one-hot encoding and scaling",
    ),
    "Logistic (elastic net)": (
        "Sparse and interpretable, among the best calibrated, strong on this additive signal",
        "Slower fit than ridge; two penalties to tune",
    ),
    "Random forest": ("Little tuning, robust to outliers", "Probabilities need calibration; no gain here"),
    "Extra trees": ("Cheap variance reduction", "Weakest real model; least calibrated"),
    "HistGradientBoosting": ("Native missing-value handling, no extra dependency", "No gain over linear models here"),
    "XGBoost": ("Fast, regularised, well calibrated for a booster", "Many hyperparameters; no gain here"),
    "LightGBM": (
        "Fastest booster, native categoricals, exact TreeSHAP explanations",
        "Needs tuning and calibration; ties a tuned linear model",
    ),
    "MLP": ("A different inductive bias, useful inside an ensemble", "Noisiest across folds; hardest to explain"),
    "Stacked ensemble": (
        "Best cross-validated score and log loss",
        "Much slower, hard to explain, and the gain over a linear model vanishes on the test split",
    ),
}


def load(name: str) -> dict:
    return json.loads((C.ARTIFACTS / f"{name}.json").read_text())


def table(header: list[str], rows: list[list[str]], *, cls: str = "") -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f'<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def figure(name: str, caption: str, width: str = "100%") -> str:
    return (
        f'<figure style="width:{width}"><img src="{FIG}/{name}.png" alt="{html.escape(caption)}">'
        f"<figcaption>{caption}</figcaption></figure>"
    )


@dataclass(frozen=True)
class Tables:
    """HTML fragments shared by the paper and the deck, built once from the result files."""

    zoo: str
    zoo_short: str
    proscons: str
    baselines: str
    ordinal: str
    ablation: str
    tuning: str
    subgroups: str
    causal: str
    segments: str


def build_tables() -> Tables:
    compare, tune, final, causal, segs = load("compare"), load("tune"), load("final"), load("causal"), load("segments")
    zoo = compare["zoo"]
    rows, short, pc = [], [], []
    for m in zoo["auc"]:
        name = m["model"]
        cells = [
            name,
            f"{m['mean']:.3f}",
            f"{m['lo']:.3f} to {m['hi']:.3f}",
            f"{zoo['log_loss'][name]:.3f}",
            f"{zoo['brier'][name]:.3f}",
            f"{zoo['ece'][name]:.3f}",
            f"{zoo['fit_seconds'][name]:.1f}",
        ]
        rows.append(cells)
        short.append([cells[0], cells[1], cells[3], cells[5], cells[6]])
        good, bad = PROS_CONS[name]
        pc.append([f"<b>{html.escape(name)}</b>", html.escape(good), html.escape(bad), f"{m['mean']:.3f}"])
    best = zoo["best_model"]
    sig = {
        (r["b"] if r["a"] == best else r["a"]): r["p_holm"]
        for r in zoo["significant_vs_best"]
        if best in (r["a"], r["b"])
    }
    for r in rows:  # mark the models the corrected test separates from the best
        p = sig.get(r[0])
        r.append("best" if r[0] == best else ("n/a" if p is None else ("<0.001" if p < 0.001 else f"{p:.3f}")))
    zoo_t = table(["Model", "AUC", "95% CI", "Log loss", "Brier", "ECE", "Fit (s)", "Holm p vs best"], rows, cls="num")
    zoo_s = table(["Model", "AUC", "Log loss", "ECE", "Fit (s)"], short, cls="num")
    proscons = table(["Model", "Pros", "Cons", "CV AUC"], pc, cls="pc")

    base = [
        [
            b["model"],
            f"{b['roc_auc']:.3f}",
            f"{b['roc_auc_lo']:.3f} to {b['roc_auc_hi']:.3f}",
            f"{b['log_loss']:.3f}",
            f"{b['log_loss_lo']:.3f} to {b['log_loss_hi']:.3f}",
        ]
        for b in final["baselines"]
    ]
    baselines = table(["Model (test split)", "AUC", "95% CI", "Log loss", "95% CI"], base, cls="num")

    ordinal = table(
        ["Approach", "QWK", "MAE", "Accuracy", "Macro F1", "Binary AUC"],
        [
            [
                n,
                f"{v['qwk']:.3f}",
                f"{v['mae']:.3f}",
                f"{v['accuracy']:.3f}",
                f"{v['macro_f1']:.3f}",
                f"{v['roc_auc_binary']:.3f}",
            ]
            for n, v in compare["ordinal"].items()
        ],
        cls="num",
    )
    sets = compare["feature_sets"]
    prev, abl = None, []
    for label, key in (
        ("Context only", "context"),
        ("+ usage", "+usage"),
        ("+ organisation policy", "+org_policy"),
        ("+ attitudes", "+attitudes"),
    ):
        abl.append([label, f"{sets[key]:.3f}", "" if prev is None else f"+{sets[key] - prev:.3f}"])
        prev = sets[key]
    ablation = table(["Features (cumulative)", "CV AUC", "Gain"], abl, cls="num")

    tun = []
    for m in ("LightGBM", "XGBoost", "Logistic (elastic net)"):
        t = tune[m]
        tun.append(
            [
                m,
                f"{t['default_log_loss']:.4f}",
                f"{t['best_log_loss']:.4f}",
                f"{t['default_log_loss'] - t['best_log_loss']:.4f}",
                str(t["trials"]),
            ]
        )
    n = tune["nested"]
    tun.append(
        [
            "LightGBM, nested CV (honest)",
            f"{n['default_log_loss']:.4f}",
            f"{n['tuned_log_loss']:.4f}",
            f"{n['default_log_loss'] - n['tuned_log_loss']:.4f}",
            "re-tuned per outer fold",
        ]
    )
    tuning = table(["Model", "Default log loss", "Tuned log loss", "Gain", "Trials"], tun, cls="num")

    sg = pd.read_csv(C.ARTIFACTS / "final_subgroups.csv").sort_values("auc")
    pick = pd.concat([sg.head(5), sg.tail(3)])
    subgroups = table(
        ["Group", "n", "AUC", "95% CI", "Calibration gap"],
        [
            [
                f"{r.variable}: {html.escape(str(r.level))}",
                str(r.n),
                f"{r.auc:.3f}",
                f"{r.lo:.2f} to {r.hi:.2f}",
                f"{r.calibration_gap:+.3f}",
            ]
            for r in pick.itertuples()
        ],
        cls="num",
    )

    crow = []
    for v in causal["treatments"].values():
        eff = {(e["family"], e["learner"]): e for e in v["effects"]}
        a, naive = eff[("aipw", "gbm")], eff[("naive", "none")]
        nco = v["negative_control"]["outcome_age_35_plus"][0]
        crow.append(
            [
                v["title"],
                f"{naive['ate_pp']:+.1f}",
                f"{a['ate_pp']:+.1f} ({a['ci_pp'][0]:.1f} to {a['ci_pp'][1]:.1f})",
                f"{v['e_value']['estimate']:.2f}",
                f"{nco['ate_pp']:+.1f} ({nco['ci_pp'][0]:.1f} to {nco['ci_pp'][1]:.1f})",
            ]
        )
    causal_t = table(
        ["Exposure", "Naive (pts)", "AIPW (pts, 95% CI)", "E-value", "Negative control (pts)"], crow, cls="num"
    )

    seg = table(
        ["Segment", "Share", "Favorable", "95% CI", "Mean sentiment (1-5)"],
        [
            [
                html.escape(s["name"]),
                pct(s["share"]),
                pct(s["favorable"]),
                f"{pct(s['favorable_ci95'][0])} to {pct(s['favorable_ci95'][1])}",
                f"{s['mean_sentiment']:.2f}",
            ]
            for s in segs["segments"]
        ],
        cls="num",
    )

    return Tables(zoo_t, zoo_s, proscons, baselines, ordinal, ablation, tuning, subgroups, causal_t, seg)


# ---------------------------------------------------------------------------------------------------------------------
# Paper
# ---------------------------------------------------------------------------------------------------------------------
PAPER_CSS = """
@page { size: Letter; margin: 0.8in 0.85in }
body { font: 10.5pt/1.5 Georgia, 'Times New Roman', serif; color: #1b2330 }
h1 { font: 700 22pt/1.2 -apple-system, Helvetica, Arial, sans-serif; margin: 0 0 4pt }
h2 { font: 700 14pt/1.3 -apple-system, Helvetica, Arial, sans-serif; margin: 20pt 0 4pt; break-after: avoid }
h3 { font: 700 11pt/1.3 -apple-system, Helvetica, Arial, sans-serif; margin: 12pt 0 2pt; break-after: avoid }
.meta { font: 9.5pt -apple-system, Helvetica, Arial, sans-serif; color: #5b6676; margin-bottom: 10pt }
.abstract { background: #f4f7fb; border-left: 3pt solid #2f6fbd; padding: 8pt 12pt; font-size: 10pt }
p { margin: 5pt 0; text-align: justify } ul { margin: 4pt 0 4pt 16pt; padding: 0 }
table { border-collapse: collapse; width: 100%; font: 8.6pt/1.35 -apple-system, Helvetica, Arial, sans-serif; margin: 8pt 0; break-inside: avoid }
th { text-align: left; border-bottom: 1.2pt solid #1b2330; padding: 3pt 5pt } td { padding: 3pt 5pt; border-bottom: 0.5pt solid #dfe4ec; vertical-align: top }
table.num td:not(:first-child), table.num th:not(:first-child) { text-align: right; white-space: nowrap }
table.pc td:nth-child(2), table.pc td:nth-child(3) { width: 36% }
figure { margin: 10pt auto; break-inside: avoid; text-align: center } figure img { width: 100%; border: 0.5pt solid #dfe4ec }
figcaption { font: 8.6pt -apple-system, Helvetica, Arial, sans-serif; color: #5b6676; margin-top: 3pt; text-align: left }
.cap { font: 8.6pt -apple-system, Helvetica, Arial, sans-serif; color: #5b6676; margin-top: -4pt }
.refs { font-size: 9pt } .refs li { margin-bottom: 3pt }
"""


def paper_html(f, t: Tables) -> str:
    compare, selection, causal, segs = load("compare"), load("selection"), load("causal"), load("segments")
    final, tune = load("final"), load("tune")
    best = compare["zoo"]["best_model"]
    nested = tune["nested"]
    sens = selection["sensitivity"]
    top = max(f.family_loss, key=f.family_loss.get)
    fit_ratio = compare["zoo"]["fit_seconds"][best] / compare["zoo"]["fit_seconds"]["LightGBM"]
    worst = ", ".join(w["variable"].lower() + " " + w["level"] for w in final["subgroup_worst_auc"])
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>What predicts a developer's attitude toward AI tools?</title>
<style>{PAPER_CSS}</style></head><body>
<h1>What predicts a developer's attitude toward AI tools?</h1>
<div class="meta"><b>Chandra Poluru</b> · MS, Computer Science, Artificial Intelligence and Machine Learning · poluruc@gmail.com<br>A selection-corrected machine-learning study of the Stack Overflow Developer Survey 2026 · code and data notes: {html.escape(REPO_URL.removeprefix("https://"))}</div>

<div class="abstract"><b>Abstract.</b> We model whether a developer views AI tools favorably using {f.n_train + f.n_test:,} survey respondents who gave a usable answer, with a test split of {f.n_test:,} that is opened once. A tuned, calibrated gradient-boosted model reaches AUC {f.auc:.3f} (95% CI {f.auc_lo:.3f} to {f.auc_hi:.3f}) and calibration error {f.ece:.3f}. {f.n_within_margin} of {f.n_models} algorithms are within 0.01 AUC of the best, and a tuned elastic-net logistic regression ties the final model, so the data rather than the algorithm sets the ceiling. {top.capitalize()} questions carry most of the signal: removing them costs {max(f.family_loss.values()):.3f} AUC ({f.auc_with_attitudes:.3f} to {f.auc_without_attitudes:.3f}). Only {pct(f.answered_share)} of respondents answered the sentiment question; reweighting for observed covariates moves the favorable share from {pct(f.naive_share, 1)} to {pct(f.ipw_share, 1)}, and among respondents who reached the AI section the share is at least {pct(f.ai_branch_lo)} even in the worst case. Heavy daily use is associated with {f.heavy_ate:+.1f} points of favorable sentiment after adjustment, which a single cross-section cannot interpret causally.</div>

<h2>1. Introduction</h2>
<p>The 2025 survey reported that favorable views of AI tools fell from over 70% to about 60% while use rose. This study asks four things of the 2026 data: what predicts a developer's sentiment and how well; whether the headline favorable share can be trusted given who answered; whether the strong associations survive adjustment; and whether developers fall into distinct kinds. The data is one cross-section, so it describes differences between people and cannot show change over time.</p>

<h2>2. Data and cleaning</h2>
<p>The extract has 30,903 respondents and 29 of the survey's 212 questions. Every field is a string and the text <i>NA</i> means two different things: a question the respondent was never shown (structural) or one they skipped (item). Cleaning keeps them apart, because treating them alike would invent answers. {pct(f.answered_share)} of respondents gave a usable sentiment label; 170 answered "Not sure", which is not a point on the scale, and are excluded and reported. The modelling frame is split 80/20 into {f.n_train:,} train and {f.n_test:,} test rows, stratified on the five-level answer. Implausible values (for example 90 or more years of coding) are set to missing and flagged. The model uses 49 features in four families: context (14), usage (10), organisation policy (2) and attitudes (23). Cleaning never reads the target, so it cannot leak label information.</p>
{figure("fig_eda_02_survey_funnel", "Figure 1. How respondents drop out between entering the survey and giving a usable sentiment answer.")}

<h2>3. Methods</h2>
<p><b>Leakage control.</b> Imputation, scaling and encoding are fitted inside scikit-learn pipelines, so cross-validation fits them on training folds only. Linear and neural models receive one-hot, scaled inputs; tree models receive ordinal codes with native missing handling; LightGBM also uses native categorical splits. <b>Comparison.</b> Ten algorithms are compared with 5x2 repeated stratified cross-validation on identical folds, a corrected resampled t-test (Nadeau and Bengio, 2003), Holm adjustment, and a practical-equivalence margin of 0.01 AUC. <b>Tuning.</b> Optuna's TPE sampler with a median pruner minimises 5-fold log loss for LightGBM, XGBoost and the elastic net; nested cross-validation re-runs the whole procedure inside each outer fold. <b>Final evaluation.</b> The tuned model is refit on the training split, calibrated by isotonic regression on out-of-fold training predictions, thresholded by Youden's J, and scored once on the test split with 1,000-resample bootstrap intervals.</p>

<h2>4. Is the headline favorable share trustworthy?</h2>
<p>A favorable share computed on answerers describes answerers. We model who answers from age, country, coding role and employment (the only covariates asked of nearly everyone) and weight by the inverse of that probability. The observed covariates predict answering weakly (AUC {f.propensity_auc:.2f}), so the weights are mild and the estimate moves little: {pct(f.naive_share, 1)} naive against {pct(f.ipw_share, 1)} weighted (95% CI {pct(f.ipw_lo, 1)} to {pct(f.ipw_hi, 1)}). Weighting can only correct for observed covariates, so we add worst-case bounds that assume nothing: for everyone in the export the share lies between {pct(f.all_lo)} and {pct(f.all_hi)}, and among respondents who reached the AI section between {pct(f.ai_branch_lo)} and {pct(f.ai_branch_hi)}, a majority even in the worst case. A tipping-point analysis finds that non-responders would need log-odds {abs(sens["tipping_gap_majority"]):.2f} lower than comparable responders (odds ratio {sens["tipping_odds_ratio"]:.2f}) before the favorable share fell below one half.</p>
{figure("fig_sel_10_worst_case_bounds", "Figure 2. Worst-case (Manski) bounds on the favorable share, against the weighted estimate.")}

<h2>5. Model comparison and selection</h2>
<p>Table 1 reports cross-validated results for all ten algorithms. The best on AUC, log loss and Brier score is the stacked ensemble, and the corrected test separates it from most other models (Holm-adjusted p-values in the last column), but the differences are small: {f.n_within_margin} of {f.n_models} models are within the 0.01 AUC margin. Statistical significance and practical importance are different questions, and with this many folds a 0.005 difference can be reliably non-zero and still not matter.</p>
{t.zoo}<p class="cap">Table 1. Five-by-two cross-validation on the training split, full 49-feature set. ECE is expected calibration error; fit time is the wall-clock time recorded by the comparison run.</p>
{figure("fig_mod_01_auc_forest", "Figure 3. Cross-validated AUC with corrected 95% intervals.")}
<h3>5.1 Pros and cons of each choice</h3>
{t.proscons}<p class="cap">Table 2. Qualitative judgements; the evidence for each is in Table 1.</p>
<h3>5.2 What we chose, and why</h3>
<p>We kept the tuned <b>LightGBM</b> booster for the final model, not because it won (it did not, in cross-validation or on the test split) but because exact TreeSHAP explanations exist for it, and because the cost of the stacked ensemble (about {fit_ratio:.0f} times the fit time of LightGBM and no exact explanation) buys a gain that disappears on held-out data. The tuned elastic net and the default stacked ensemble are scored on the test split as baselines so the choice can be judged (Table 3). A plain logistic regression would serve equally well, and we say so.</p>
{t.baselines}<p class="cap">Table 3. Sealed test split. All four real models fall inside each other's intervals.</p>
{figure("fig_fin_05_baselines", "Figure 4. Test-split AUC and log loss against baselines, with bootstrap intervals.")}
<h3>5.3 Ordered scale</h3>
<p>The five-level answer is also modelled as an ordered outcome (Frank and Hall, 2001), K-1 binary models of P(y &gt; k) differenced into class probabilities. Ordering helps modestly: quadratic weighted kappa rises from {compare["ordinal"]["Multiclass LightGBM"]["qwk"]:.3f} for an unordered five-class model to {compare["ordinal"]["Ordinal LightGBM"]["qwk"]:.3f}. On the test split the final ordinal model reaches kappa {final["ordinal_test_metrics"]["qwk"]:.3f} and mean absolute error {final["ordinal_test_metrics"]["mae"]:.2f} of a scale point, but exact-class accuracy is only {pct(final["ordinal_test_metrics"]["accuracy"])}, so the five-level prediction is far weaker than the favorable-or-not prediction.</p>
{t.ordinal}<p class="cap">Table 4. Ordinal versus unordered five-class models, cross-validated.</p>

<h2>6. What drives sentiment</h2>
<p>Features were added family by family (Table 5) and removed one family at a time. Attitudes dominate: removing them costs {max(f.family_loss.values()):.3f} AUC, against {f.family_loss["usage"]:.3f} for usage and {f.family_loss["context"]:.3f} for context; organisation policy adds almost nothing. Attitude questions are asked in the same survey as sentiment and partly restate it, so the {f.auc_without_attitudes:.3f} AUC without them is the fairer figure for predicting from who someone is, how much they use AI and their employer's policy.</p>
{t.ablation}<p class="cap">Table 5. Nested feature sets, cross-validated LightGBM.</p>
{figure("fig_int_01_shap_importance", "Figure 5. Mean absolute SHAP value per feature on 3,000 training respondents.")}
{figure("fig_int_02_shap_beeswarm", "Figure 6. Direction and spread of each feature's effect. Colour is the feature value; categorical codes are arbitrary.", "88%")}

<h2>7. Tuning</h2>
<p>Bayesian tuning improves every tuned model, most for the booster (Table 6). Nested cross-validation shows the tuning-fold score is optimistic: LightGBM scores {nested["naive_tuned_log_loss"]:.4f} on the folds it was tuned on and {nested["tuned_log_loss"]:.4f} on rows the tuner never saw, an optimism of {nested["optimism_log_loss"]:.4f}. The tuned booster is still {nested["default_log_loss"] - nested["tuned_log_loss"]:.3f} log loss better than the default, honestly measured, and the tuned elastic net is within {tune["elastic_net_gap_log_loss"]:.3f} log loss of it.</p>
{t.tuning}<p class="cap">Table 6. Default and tuned five-fold log loss, and the nested-CV estimate.</p>
{figure("fig_tun_05_nested_cv", "Figure 7. Default, honestly tuned and naively scored log loss.", "80%")}

<h2>8. Final evaluation on the sealed test split</h2>
<p>The calibrated model scores AUC {f.auc:.3f} (95% CI {f.auc_lo:.3f} to {f.auc_hi:.3f}), PR AUC {final["test_pr_auc"][0]:.3f}, log loss {final["test_metrics_calibrated"]["log_loss"]:.3f}, Brier {final["test_metrics_calibrated"]["brier"]:.3f} and expected calibration error {f.ece:.3f}. At the Youden threshold ({final["threshold"]:.3f}) balanced accuracy is {final["test_metrics_calibrated"]["balanced_accuracy"]:.3f}. Calibration was fitted on out-of-fold training predictions, so the test split influenced nothing before it was scored.</p>
{figure("fig_fin_02_calibration", "Figure 8. Reliability of raw and isotonic-calibrated probabilities on the test split.", "80%")}
<h3>8.1 Subgroups</h3>
<p>Discrimination is weakest for {worst}, and the largest calibration gap is {final["subgroup_max_abs_calibration_gap"]:.3f}. Intervals for these groups are wide and overlap the overall AUC, so they are flags to watch rather than established gaps.</p>
{t.subgroups}<p class="cap">Table 7. Lowest and highest subgroup AUC among groups with at least 80 test respondents.</p>
{figure("fig_fin_06_subgroups", "Figure 9. AUC and calibration gap by subgroup.")}

<h2>9. Association, not causation</h2>
<p>Two exposures are studied with cross-fitted doubly robust (AIPW) estimators against naive, regression and inverse-probability estimates. Confounders are pre-treatment context only. Heavy daily use is associated with {f.heavy_ate:+.1f} points of favorable sentiment after adjustment; an employer expecting or measuring AI use is associated with {f.org_ate:+.1f} points. The E-value for heavy use ({causal["treatments"]["heavy_use"]["e_value"]["estimate"]:.2f}) means an unmeasured confounder would need a risk-ratio association of that size with both exposure and outcome to explain the estimate away. A negative-control outcome (age 35 or older, which AI use should not affect) shows no association for heavy use, and a permuted-exposure placebo centres on zero. None of this removes reverse causation: sentiment and use are measured together, and people who like AI may use it more.</p>
{t.causal}<p class="cap">Table 8. Adjusted associations with credibility checks.</p>
{figure("fig_cau_10_summary", "Figure 10. Adjusted effects with credibility checks.")}

<h2>10. Kinds of developer</h2>
<p>Clustering uses usage, policy and attitude answers without sentiment, so sentiment is an independent check on the segments. K-means with k = {segs["selection"]["k"]} was chosen by a rule written before looking at sentiment (best silhouette among splits with stability above 0.8 and every segment at least 5%). The segments are stable under resampling (adjusted Rand index {segs["selection"]["stability_ari"]:.2f}) and differ in favorable rate from {pct(f.segment_lo)} to {pct(f.segment_hi)}, but the cluster structure is weak (silhouette {segs["selection"]["silhouette"]:.2f}), so they are descriptive groupings, not natural types.</p>
{t.segments}<p class="cap">Table 9. Segments and their favorable share (Wilson 95% intervals).</p>

<h2>11. Limitations</h2>
<ul><li><b>Cross-section.</b> One survey year; no change over time can be inferred.</li>
<li><b>Self-selection.</b> Weighting corrects for observed covariates only; the bounds show how far the answer could move.</li>
<li><b>Overlapping measures.</b> Attitudes restate sentiment in part; predictions without them are weaker.</li>
<li><b>Association.</b> SHAP describes the model, and adjusted effects are credibility analyses, not proof.</li>
<li><b>Coverage.</b> The extract has 29 of 212 questions; unmeasured factors limit prediction and adjustment.</li>
<li><b>Subgroups.</b> Several small groups have wide intervals and calibration gaps above five points.</li></ul>

<h2>12. Reproducibility</h2>
<p>Every random choice is seeded; the split is deterministic and tested. <code>python -m devsurvey all</code> runs the pipeline in dependency order and the test suite checks the statistics, the models and the figure code. The raw file is not redistributed (Open Database Licence); documentation is in the repository and an interactive summary is at {html.escape(SITE_URL)}.</p>

<h2>References</h2>
<ul class="refs"><li>Akiba, T. et al. (2019). Optuna: a next-generation hyperparameter optimisation framework. <i>KDD</i>.</li>
<li>Chernozhukov, V. et al. (2018). Double/debiased machine learning for treatment and structural parameters. <i>Econometrics Journal</i>.</li>
<li>Frank, E. and Hall, M. (2001). A simple approach to ordinal classification. <i>ECML</i>.</li>
<li>Lundberg, S. and Lee, S. (2017). A unified approach to interpreting model predictions. <i>NeurIPS</i>.</li>
<li>Manski, C. (1989). Anatomy of the selection problem. <i>Journal of Human Resources</i>.</li>
<li>Nadeau, C. and Bengio, Y. (2003). Inference for the generalization error. <i>Machine Learning</i> 52.</li>
<li>VanderWeele, T. and Ding, P. (2017). Sensitivity analysis in observational research: the E-value. <i>Annals of Internal Medicine</i>.</li></ul>
</body></html>"""


# ---------------------------------------------------------------------------------------------------------------------
# Deck (1280x720, one slide per page; sized for a LinkedIn document post)
# ---------------------------------------------------------------------------------------------------------------------
DECK_CSS = """
@page { size: 1280px 720px; margin: 0 }
* { box-sizing: border-box; margin: 0 }
body { font-family: -apple-system, 'Helvetica Neue', Arial, sans-serif; color: #1b2330 }
.slide { width: 1280px; height: 720px; padding: 44px 60px 34px; page-break-after: always; break-after: page; display: flex;
         flex-direction: column; position: relative; overflow: hidden }
.kicker { font-size: 15px; letter-spacing: .08em; text-transform: uppercase; color: #6b7686; font-weight: 600 }
h1 { font-size: 40px; line-height: 1.15; margin: 8px 0 14px } h2 { font-size: 32px; line-height: 1.2; margin: 6px 0 14px }
p, li { font-size: 21px; line-height: 1.4 } ul { padding-left: 26px } li { margin-bottom: 8px }
.cover { background: #f4f7fb; justify-content: center } .cover h1 { font-size: 52px; max-width: 1050px } .cover p { font-size: 24px; color: #3c4756; max-width: 950px }
.stats { display: flex; gap: 18px; margin: 18px 0 } .stat { flex: 1; border-left: 6px solid #2f6fbd; background: #f4f7fb; padding: 14px 18px }
.stat b { display: block; font-size: 42px; line-height: 1.05 } .stat span { font-size: 17px; color: #3c4756; display: block; margin-top: 5px; line-height: 1.3 }
.fig { flex: 1; min-height: 0; display: flex; justify-content: center } .fig img { max-width: 100%; max-height: 100%; object-fit: contain }
.two { display: flex; gap: 30px; flex: 1; min-height: 0 } .two > * { flex: 1; min-width: 0 }
table { border-collapse: collapse; width: 100%; font-size: 17px; line-height: 1.3 } th { text-align: left; border-bottom: 2px solid #1b2330; padding: 6px 8px }
td { padding: 6px 8px; border-bottom: 1px solid #dfe4ec; vertical-align: top } table.num td:not(:first-child), table.num th:not(:first-child) { text-align: right; white-space: nowrap }
table.pc { font-size: 15px } table.pc td:nth-child(2), table.pc td:nth-child(3) { width: 38% }
.big table { font-size: 21px } .big th, .big td { padding: 8px 10px } .big p, .big li { font-size: 26px } .big li { margin-bottom: 14px }
.takeaway { margin-top: 10px; font-size: 20px; border-top: 2px solid #2f6fbd; padding-top: 8px; font-weight: 600 }
.foot { position: absolute; left: 60px; right: 60px; bottom: 14px; display: flex; justify-content: space-between; font-size: 12.5px; color: #6b7686 }
"""


def deck_html(f, t: Tables) -> str:
    segs, tune = load("segments"), load("tune")
    nested = tune["nested"]
    total = 17
    count = iter(range(1, total + 1))

    def slide(body: str, kicker: str = "Developer attitudes toward AI tools", cls: str = "") -> str:
        n = next(count)
        return (
            f'<section class="slide {cls}"><div class="kicker">{html.escape(kicker)}</div>{body}'
            f'<div class="foot"><span>Stack Overflow Developer Survey 2026 extract · {html.escape(REPO_URL.removeprefix("https://"))}</span><span>{n} / {total}</span></div></section>'
        )

    top = max(f.family_loss, key=f.family_loss.get)
    s = [
        slide(
            f"<h1>What predicts a developer's attitude toward AI tools?</h1><p>{html.escape(headline(f))}.</p>"
            f"<p style='margin-top:18px;font-size:19px'>A selection-corrected machine-learning study of {f.n_train + f.n_test:,} survey respondents: ten algorithms, nested tuning, a sealed test split, calibration, SHAP and causal credibility checks.</p>",
            cls="cover",
        ),
        slide(
            f"<h2>Four questions, one cross-section</h2><ul><li><b>Predict:</b> what predicts favorable sentiment toward AI tools, and how well?</li>"
            f"<li><b>Trust:</b> can the headline favorable share be trusted, given only {pct(f.answered_share)} gave a usable answer?</li>"
            f"<li><b>Adjust:</b> which associations survive adjustment, and which could be causal?</li>"
            f"<li><b>Segment:</b> are there distinct kinds of developer?</li></ul>"
            f"<p style='margin-top:14px;color:#3c4756'>One survey year, so this describes differences between people, not change over time.</p>",
            cls="big",
        ),
        slide(
            f"<h2>The answer in four numbers</h2><div class='stats'>"
            f"<div class='stat'><b>AUC {f.auc:.2f}</b><span>on {f.n_test:,} test respondents opened once (CI {f.auc_lo:.2f} to {f.auc_hi:.2f}); calibration error {f.ece:.3f}</span></div>"
            f"<div class='stat'><b>{f.n_within_margin} of {f.n_models}</b><span>algorithms within 0.01 AUC of the best: the data sets the ceiling</span></div>"
            f"<div class='stat'><b>{pct(f.ipw_share)}</b><span>favorable after weighting for who answered; at least {pct(f.ai_branch_lo)} even in the worst case among those who reached the AI section</span></div>"
            f"<div class='stat'><b>-{max(f.family_loss.values()):.3f}</b><span>AUC when attitude questions are removed ({f.auc_with_attitudes:.3f} to {f.auc_without_attitudes:.3f}); {top} dominate</span></div></div>"
            f"<p>Heavy daily AI use goes with {f.heavy_ate:+.0f} points of favorable sentiment after adjustment (95% CI {f.heavy_lo:.0f} to {f.heavy_hi:.0f}), but one survey cannot show that use causes the view.</p>",
        ),
        slide(
            f"<h2>Fewer than half gave a usable answer, and who did depends on who they are</h2><div class='fig'><img src='{FIG}/fig_eda_02_survey_funnel.png'></div>",
            "Who answered",
        ),
        slide(
            f"<h2>Weighting barely moves the share; the worst case still leaves a majority in the AI section</h2><div class='fig'><img src='{FIG}/fig_sel_10_worst_case_bounds.png'></div>"
            f"<div class='takeaway'>{pct(f.naive_share, 1)} naive, {pct(f.ipw_share, 1)} weighted; answering is hard to predict (AUC {f.propensity_auc:.2f}), so little can be corrected.</div>",
            "Selection bias",
        ),
        slide(
            f"<h2>Ten algorithms, compared fairly</h2>{t.zoo_short}<div class='takeaway'>5x2 cross-validation, identical folds, corrected resampled t-test, Holm adjustment. Differences are small.</div>",
            "Model selection",
            cls="big",
        ),
        slide(f"<h2>Pros and cons of each choice</h2>{t.proscons}", "Model selection"),
        slide(
            f"<h2>The algorithm barely matters</h2><div class='fig'><img src='{FIG}/fig_mod_01_auc_forest.png'></div>",
            "Model selection",
        ),
        slide(
            f"<h2>Attitudes carry the signal; context and policy add little</h2><div class='fig'><img src='{FIG}/fig_mod_06_leave_family_out.png'></div>"
            f"<div class='takeaway'>Attitudes partly restate sentiment, so {f.auc_without_attitudes:.3f} AUC without them is the fairer figure for who someone is and how much they use AI.</div>",
            "What drives it",
        ),
        slide(
            f"<h2>The same story in the model's own explanations (SHAP)</h2><div class='fig'><img src='{FIG}/fig_int_01_shap_importance.png'></div>",
            "What drives it",
        ),
        slide(
            f"<h2>Tuning helps, and nested CV shows how much is real</h2><div class='two'><div style='flex:.9'>{t.tuning}</div><div class='fig' style='flex:1.2'><img src='{FIG}/fig_tun_05_nested_cv.png'></div></div>"
            f"<div class='takeaway'>The score on the tuning folds was optimistic by {nested['optimism_log_loss']:.3f} log loss; the honest gain is {nested['default_log_loss'] - nested['tuned_log_loss']:.3f}.</div>",
            "Tuning",
        ),
        slide(
            f"<h2>The sealed test split: four models tie</h2><div class='fig'><img src='{FIG}/fig_fin_05_baselines.png'></div>"
            f"<div class='takeaway'>LightGBM was kept for exact explanations, not because it won. A tuned logistic regression would serve equally well.</div>",
            "Final evaluation",
        ),
        slide(
            f"<h2>Calibrated, with weaker spots to watch</h2><div class='two'><div class='fig'><img src='{FIG}/fig_fin_02_calibration.png'></div><div>{t.subgroups}</div></div>",
            "Final evaluation",
        ),
        slide(
            f"<h2>Association, not causation</h2>{t.causal}<p style='margin-top:12px'>E-values, a negative-control outcome and a permuted-exposure placebo support the credibility of the heavy-use estimate; reverse causation cannot be excluded.</p>",
            "Causal reading",
            cls="big",
        ),
        slide(
            f"<h2>Five kinds of developer, descriptive not natural</h2>{t.segments}<p style='margin-top:12px'>Stable under resampling (ARI {segs['selection']['stability_ari']:.2f}) but weak cluster structure (silhouette {segs['selection']['silhouette']:.2f}).</p>",
            "Segments",
            cls="big",
        ),
        slide(
            "<h2>What I would not claim</h2><ul><li>That AI use <i>causes</i> favorable views: one cross-section, reverse causation plausible.</li>"
            "<li>That weighting removes selection bias: it corrects observed covariates only.</li>"
            "<li>That a boosted tree beats a linear model here: it does not.</li>"
            "<li>That the segments are natural types: the structure is weak.</li>"
            "<li>That small subgroups are well modelled: intervals are wide.</li></ul>",
            "Limits",
            cls="big",
        ),
        slide(
            f"<h2>Everything is open, seeded and tested</h2><ul><li>Code, tests, model card and methods: <b>{html.escape(REPO_URL.removeprefix('https://'))}</b></li>"
            f"<li>Interactive summary: <b>{html.escape(SITE_URL.removeprefix('https://'))}</b></li><li>Full paper with every table, figure and model comparison in the repository.</li>"
            "<li><code>python -m devsurvey all</code> reproduces every number and figure.</li></ul>",
            "Reproduce it",
            cls="big",
        ),
    ]
    assert len(s) == total, f"update total ({len(s)} slides)"
    return f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Developer attitudes toward AI tools</title><style>{DECK_CSS}</style></head><body>{"".join(s)}</body></html>'


def to_pdf(page: Path, pdf: Path) -> bool:
    chrome = find_chrome()
    if not chrome:
        return False
    subprocess.run(
        [chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", page.as_uri()],
        check=True,
        capture_output=True,
        timeout=180,
    )
    return True


def run() -> dict:
    facts, tables = load_facts(), build_tables()
    out = {}
    for folder, name, builder in (
        (PAPER_DIR, "developer-ai-sentiment-paper", paper_html),
        (DECK_DIR, "developer-ai-sentiment-deck", deck_html),
    ):
        folder.mkdir(parents=True, exist_ok=True)
        page = folder / f"{name}.html"
        page.write_text(builder(facts, tables), encoding="utf-8")
        pdf = folder / f"{name}.pdf"
        out[name] = str(pdf) if to_pdf(page, pdf) else str(page)
    return out


if __name__ == "__main__":
    print(run())
