"""Selection (non-response) correction: how much of the 62.8% favorable share is "who chose to answer"?

Question
--------
The favorable share is measured on respondents who *chose* to answer the AI-sentiment question. If answering is
related to who people are (young developers answer less, people who stop the survey early never answer), the naive
share describes the answerers, not the developers in the survey. This module re-weights the answerers so that they
resemble everybody the survey reached, and shows how far the headline number moves.

Method
------
1. *Propensity model.* Model P(answered | covariates asked of everyone) on every row, using only those covariates
   (``Age``, ``Country``, ``CodeMain``, ``Employment`` plus any other column that is essentially never missing) and
   never the target. Logistic, ridge-penalised logistic and gradient boosting are compared by 5-fold
   cross-validated log loss and calibration; the lowest log loss is used.
2. *Weights.* Inverse-probability weights, stabilised by the marginal response rate and trimmed at a high quantile.
   Overlap (positivity) is checked on the propensity distribution, the weight distribution and the Kish effective
   sample size.
3. *Estimate.* The (Hajek) weighted favorable share of the training-frame respondents. The 95% interval is a
   percentile bootstrap in which the propensity model is **re-fitted inside every resample**, so uncertainty from
   estimating the weights is included.
4. *Sensitivity.* IPW cannot see unobserved drivers of non-response, so the result is stress-tested two ways: a
   tipping-point analysis that shifts the log-odds of "favorable" for non-responders by a chosen gap, and
   assumption-free worst-case (Manski) bounds.

Assumptions and honest limits
-----------------------------
* IPW corrects only for **observed** covariates (missing at random given the covariates). It cannot correct for
  non-response that depends on unobserved things such as how enthusiastic a person is about AI. That is exactly
  why the sensitivity analysis and the bounds exist.
* Positivity: a group with zero responders cannot be re-weighted into existence. Developers who left before the
  Country question have a response probability of exactly zero; they are removed from the weighted population and
  handled only through the bounds. The estimand is therefore "favorable share among the survey respondents who gave
  a country, had they all answered", not "among all developers".
* The outcome side uses the training frame only. The sealed test split is never read for labels; for test rows only
  the fact *that* they answered (a response indicator, not the answer) enters the propensity model.
"""

from __future__ import annotations

import json
import textwrap
from collections.abc import Callable
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.figure import Figure
from scipy.special import expit, logit
from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from threadpoolctl import threadpool_limits

from . import config as C
from . import evaluate as E
from . import pipeline as P
from . import viz

# ---------------------------------------------------------------------------------------------
# Constants (every threshold is named so the analysis can be audited and re-tuned in one place)
# ---------------------------------------------------------------------------------------------
N_JOBS = 2  # other jobs share the machine
N_FOLDS = 5  # CV folds for the propensity-model comparison
N_BOOTSTRAP = 500  # bootstrap resamples; each one re-fits the propensity and outcome models
ALPHA = 0.05  # two-sided: 95% intervals
TRIM_QUANTILE = 0.99  # stabilised weights above this quantile are capped (bias-variance trade-off)
PROPENSITY_FLOOR = 1e-3  # numerical guard against 1/0; far below any propensity seen on this data
LOW_PROPENSITY = 0.10  # responders below this carry large weights; reported as an overlap diagnostic
MAX_COVARIATE_MISSING = 0.02  # "essentially never missing" for a column to qualify as asked of everyone
MISSING_LEVEL = "Not stated"  # an explicit category: *not answering* a demographic question is informative
MIN_GROUP_N = 100  # smallest responder count for a subgroup to get its own estimate
MIN_LEVEL_SHARE = 0.01  # covariate levels rarer than this are left out of the balance plot (SMDs are noise)
SMD_THRESHOLD = 0.10  # conventional "balanced" cut-off for a standardised mean difference
MAJORITY = 0.5  # the tipping point asks when "most developers are favorable" stops being true
RIDGE_C_GRID = np.logspace(-3, 1, 9)  # inverse regularisation strengths searched by the ridge candidate
OUTCOME_MODEL_C = 1.0  # mild L2 for the outcome model used only in the sensitivity analysis
DELTA_GRID = np.round(np.arange(-4.0, 2.0 + 1e-9, 0.1), 2)  # log-odds gap non-responders vs responders; has 0.0
GB_PARAMS = {
    "max_depth": 3,
    "learning_rate": 0.05,
    "max_iter": 300,
    "min_samples_leaf": 40,
    "l2_regularization": 1.0,
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 20,
}

CORE_COVARIATES = ["age" if col == "Age" else col for col in C.ALWAYS_ASKED]
# Never usable as propensity covariates: ids and the target, plus columns that are *consequences of the survey
# route* (in_ai_branch, answered_sentiment) or are zero-filled flags that hide missingness.
NON_COVARIATE_COLUMNS = {
    C.ID_COL,
    C.TARGET_ORDINAL,
    C.TARGET_BINARY,
    "sentiment_label",
    "in_ai_branch",
    "answered_sentiment",
    "years_code_flagged",
    "work_exp_flagged",
    "responded",
    "favorable_train",
}
AGE_LABEL = {code: name.replace(" years old", "").replace(" years or older", "+") for name, code in C.AGE_MAP.items()}
ROLE_COL = "Role"
RESPONDED = "responded"
OUTCOME = "favorable_train"  # favorable flag, present only for training-frame respondents

# Shared look for figures
TITLE_CHARS_PER_INCH = 8.4  # bold 13 pt title; wraps before the right edge of the figure
RESPONSE_LABEL_LIMIT = 30  # country panel is tall and narrow; keep its labels from widening the canvas
LABEL_LIMIT = 44  # axis-label length before truncation with an ellipsis
WELL_CALIBRATED_ECE = 0.02  # expected calibration error below this is called "well calibrated" in titles
MODERATE_ESS_SHARE = 0.90  # effective sample size above this share of n is called "moderate" weighting
AUC_AXIS_HALF_SPAN = 0.01  # AUC axis never zoomed tighter than this, so tiny gaps do not look large
ECE_AXIS_HALF_SPAN = 0.01
LOG_LOSS_AXIS_PAD = 1.25  # log-loss axis covers the +/-1 SE bars plus this multiple of their spread
COVARIATE_NAME = {"age": "Age", "CodeMain": "Coding role"}  # readable names for the balance-plot rows
NAIVE_COLOR = viz.GREY
IPW_COLOR = viz.BLUE
SENSITIVITY_COLOR = viz.ORANGE
BOUND_COLOR = viz.PURPLE


# ---------------------------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------------------------
def select_covariates(clean: pd.DataFrame, max_missing: float = MAX_COVARIATE_MISSING) -> list[str]:
    """Columns usable for the propensity model: the always-asked core plus any other near-complete column.

    The model must only see information that exists for responders *and* non-responders alike. Columns that are
    structurally missing for people who left the survey early (Role, Industry, every AI question) would make the
    propensity trivially predictable and are excluded by the missing-share rule. ``in_ai_branch`` is excluded by
    name: it is a consequence of the survey route, so conditioning on it would hide the very non-response we want
    to correct for.
    """
    extras = [
        col
        for col in clean.columns
        if col not in CORE_COVARIATES and col not in NON_COVARIATE_COLUMNS and clean[col].isna().mean() <= max_missing
    ]
    return list(CORE_COVARIATES) + extras


def as_categories(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Covariates as strings with an explicit "Not stated" level, so a missing answer is modelled, not dropped."""
    out = pd.DataFrame(index=frame.index)
    for col in columns:
        values = frame[col].map(AGE_LABEL) if col == "age" else frame[col]
        out[col] = values.astype("object").where(values.notna(), MISSING_LEVEL).astype(str)
    return out


def build_analysis_frame() -> pd.DataFrame:
    """All clean rows with covariates, a response indicator and the favorable flag for training rows only.

    The response indicator is "has a usable sentiment answer" (the 170 "Not sure" are non-responders for the
    purpose of a favorable share). Labels are taken from ``load_train`` so that no test label can reach the
    outcome side by construction.
    """
    clean = P.load_clean()
    train = P.load_train()
    frame = clean.drop(columns=[C.TARGET_ORDINAL, C.TARGET_BINARY, "sentiment_label"]).copy()
    frame[RESPONDED] = clean[C.TARGET_ORDINAL].notna().astype(int)  # status only, never the answer
    frame[OUTCOME] = frame[C.ID_COL].map(train.set_index(C.ID_COL)[C.TARGET_BINARY])
    return frame


def unsupported_rows(cats: pd.DataFrame, responded: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    """Rows in a covariate level with *zero* responders: their propensity is 0, so weighting cannot represent them.

    Iterates because dropping one level can empty another. Returns a boolean mask over rows and a description of
    every violating level, so the exclusion is audited rather than silent.
    """
    keep = np.ones(len(cats), dtype=bool)
    violations: list[dict] = []
    changed = True
    while changed:
        changed = False
        for col in cats.columns:
            counts = pd.DataFrame({"level": cats[col].to_numpy()[keep], "r": responded[keep]})
            by_level = counts.groupby("level")["r"].agg(["sum", "size"])
            for level in by_level.index[by_level["sum"] == 0]:
                violations.append({"covariate": col, "level": str(level), "n_rows": int(by_level.loc[level, "size"])})
                keep &= ~(cats[col].to_numpy() == level)
                changed = True
    return ~keep, violations


@dataclass(frozen=True)
class Design:
    """Covariates as numbers: integer codes (for trees) and one-hot columns (for linear models and balance).

    Levels are ordered by frequency, so level 0 of every covariate is its most common one and serves as the
    reference category that is dropped from the linear-model matrix (avoids a collinear design).
    """

    names: list[str]  # one-hot column names, "covariate=level"
    source: np.ndarray  # covariate each one-hot column came from
    codes: np.ndarray  # (n, k) integer level codes
    onehot: np.ndarray  # (n, p) full one-hot, float32
    is_reference: np.ndarray  # (p,) True for the dropped reference level of each covariate

    @property
    def linear_matrix(self) -> np.ndarray:
        """One-hot matrix without reference levels (full rank when an intercept is added)."""
        return self.onehot[:, ~self.is_reference]


def build_design(cats: pd.DataFrame) -> Design:
    """Encode a table of string covariates as a :class:`Design` (levels ordered by frequency)."""
    names: list[str] = []
    source: list[str] = []
    reference: list[bool] = []
    codes = np.zeros(cats.shape, dtype=np.int64)
    blocks: list[np.ndarray] = []
    for j, col in enumerate(cats.columns):
        levels = cats[col].value_counts().index.tolist()
        level_code = {level: i for i, level in enumerate(levels)}
        codes[:, j] = cats[col].map(level_code).to_numpy()
        blocks.append(np.eye(len(levels), dtype=np.float32)[codes[:, j]])
        names += [f"{col}={level}" for level in levels]
        source += [col] * len(levels)
        reference += [i == 0 for i in range(len(levels))]
    return Design(names, np.array(source), codes, np.hstack(blocks), np.array(reference))


@dataclass(frozen=True)
class Population:
    """The weighted population: rows with positive response probability, plus the full table for descriptives."""

    all_rows: pd.DataFrame
    all_categories: pd.DataFrame
    covariates: list[str]
    supported: pd.DataFrame  # rows kept for the propensity model and the estimate
    categories: pd.DataFrame
    violations: list[dict]
    design: Design
    responded: np.ndarray
    outcome: np.ndarray  # favorable flag for training respondents, NaN everywhere else

    @property
    def is_outcome_unit(self) -> np.ndarray:
        """Training-frame respondents: the only rows whose favorable flag is allowed to enter the estimate."""
        return ~np.isnan(self.outcome)


def build_population(frame: pd.DataFrame) -> Population:
    """Choose covariates, enforce positivity by dropping zero-response strata, and encode the design."""
    covariates = select_covariates(frame)
    all_categories = as_categories(frame, covariates)
    drop, violations = unsupported_rows(all_categories, frame[RESPONDED].to_numpy())
    supported = frame.loc[~drop].reset_index(drop=True)
    categories = all_categories.loc[~drop].reset_index(drop=True)
    return Population(
        all_rows=frame,
        all_categories=all_categories,
        covariates=covariates,
        supported=supported,
        categories=categories,
        violations=violations,
        design=build_design(categories),
        responded=supported[RESPONDED].to_numpy(),
        outcome=supported[OUTCOME].to_numpy(dtype=float),
    )


# ---------------------------------------------------------------------------------------------
# Propensity models and their comparison
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    """A propensity-model candidate: which feature matrix it reads and how to build a fresh estimator."""

    key: str
    label: str
    uses_codes: bool  # True: integer level codes (trees); False: one-hot without reference levels
    factory: Callable[[], BaseEstimator]

    def features(self, design: Design) -> np.ndarray:
        return design.codes if self.uses_codes else design.linear_matrix


def candidate_specs(n_covariates: int) -> list[ModelSpec]:
    """Logistic, ridge logistic and gradient boosting: increasing flexibility, so the comparison is informative.

    All three see the same covariates. With four low-cardinality covariates a plain logistic model is a strong
    baseline; boosting can only win by finding interactions, which is what the comparison tests.
    """
    return [
        ModelSpec("logistic", "Logistic (no penalty)", False, lambda: LogisticRegression(C=np.inf, max_iter=2000)),
        ModelSpec(
            "ridge_logistic",
            "Ridge logistic (CV-tuned)",
            False,
            lambda: GridSearchCV(LogisticRegression(max_iter=2000), {"C": RIDGE_C_GRID}, scoring="neg_log_loss", cv=3),
        ),
        ModelSpec(
            "gradient_boosting",
            "Gradient boosting",
            True,
            lambda: HistGradientBoostingClassifier(
                categorical_features=[True] * n_covariates, random_state=C.SEED, **GB_PARAMS
            ),
        ),
    ]


def freeze_hyperparameters(spec: ModelSpec, fitted: BaseEstimator) -> ModelSpec:
    """Fix tuned hyperparameters so every bootstrap resample re-fits coefficients but does not re-tune.

    Re-tuning inside each resample would multiply the cost by the grid size for no change in what the interval
    means (the penalty strength is a property of the data size, not of the particular resample).
    """
    if isinstance(fitted, GridSearchCV):
        best_c = float(fitted.best_params_["C"])
        return ModelSpec(spec.key, spec.label, spec.uses_codes, lambda: LogisticRegression(C=best_c, max_iter=2000))
    return spec


@dataclass
class ModelScore:
    """Out-of-fold performance of one propensity model."""

    key: str
    label: str
    log_loss: float
    log_loss_se: float  # standard error across CV folds
    brier: float
    auc: float
    ece: float
    calibration_slope: float  # slope of outcome on logit(prediction); 1 is ideal, <1 means over-confident
    oof: np.ndarray = field(repr=False)


def calibration_slope(responded: np.ndarray, prob: np.ndarray) -> float:
    """Slope of a logistic recalibration on logit(p): a one-number summary of over/under-confidence."""
    clipped = np.clip(prob, PROPENSITY_FLOOR, 1 - PROPENSITY_FLOOR)
    recal = LogisticRegression(C=np.inf, max_iter=1000).fit(logit(clipped).reshape(-1, 1), responded)
    return float(recal.coef_[0, 0])


def score_model(spec: ModelSpec, design: Design, responded: np.ndarray) -> ModelScore:
    """Stratified K-fold out-of-fold predictions and the metrics computed from them.

    Out-of-fold predictions are what makes the log loss honest: a flexible model scored on its own training rows
    would always look best.
    """
    features = spec.features(design)
    oof = np.zeros(len(responded))
    fold_losses = []
    splitter = StratifiedKFold(N_FOLDS, shuffle=True, random_state=C.SEED)
    for train_idx, test_idx in splitter.split(features, responded):
        model = spec.factory().fit(features[train_idx], responded[train_idx])
        oof[test_idx] = model.predict_proba(features[test_idx])[:, 1]
        fold_losses.append(log_loss(responded[test_idx], oof[test_idx]))
    return ModelScore(
        key=spec.key,
        label=spec.label,
        log_loss=float(log_loss(responded, oof)),
        log_loss_se=float(np.std(fold_losses, ddof=1) / np.sqrt(N_FOLDS)),
        brier=float(brier_score_loss(responded, oof)),
        auc=float(roc_auc_score(responded, oof)),
        ece=E.expected_calibration_error(responded, oof),
        calibration_slope=calibration_slope(responded, oof),
        oof=oof,
    )


def baseline_log_loss(responded: np.ndarray) -> float:
    """Log loss of predicting the marginal response rate for everyone: the floor any covariate model must beat."""
    rate = responded.mean()
    return float(log_loss(responded, np.full(len(responded), rate)))


# ---------------------------------------------------------------------------------------------
# Weights, effective sample size and the pure estimators
# ---------------------------------------------------------------------------------------------
def stabilised_weights(propensity: np.ndarray, marginal_rate: float) -> np.ndarray:
    """``marginal_rate / propensity``: inverse-probability weights scaled so that they average about one.

    Stabilising does not change a normalised (Hajek) estimate; it keeps the weights on an interpretable scale
    ("this respondent stands for 2.3 comparable developers, relative to average") and is what trimming acts on.
    """
    return marginal_rate / np.clip(propensity, PROPENSITY_FLOOR, 1.0)


def trim_weights(
    weights: np.ndarray, reference: np.ndarray, quantile: float = TRIM_QUANTILE
) -> tuple[np.ndarray, float]:
    """Cap weights at a quantile of the weights that are actually used. Returns (trimmed weights, cap).

    A few respondents from rarely-answering groups can receive huge weights; capping trades a small bias for a
    large variance reduction, the usual choice when the effective sample size collapses.
    """
    cap = float(np.quantile(reference, quantile))
    return np.minimum(weights, cap), cap


def effective_sample_size(weights: np.ndarray) -> float:
    """Kish's ESS, ``(sum w)^2 / sum w^2``: how many equally-weighted respondents carry the same information."""
    weights = np.asarray(weights, dtype=float)
    return float(weights.sum() ** 2 / np.sum(weights**2))


def weighted_share(outcome: np.ndarray, weights: np.ndarray) -> float:
    """Normalised (Hajek) weighted mean: robust to the weights not summing to the population size."""
    return float(np.sum(weights * outcome) / np.sum(weights))


def grouped_weighted_share(codes: np.ndarray, n_levels: int, outcome: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Hajek share per subgroup; ``codes`` < 0 or a NaN outcome drop the row; empty groups give NaN."""
    valid = (codes >= 0) & ~np.isnan(outcome)
    num = np.bincount(codes[valid], weights=(weights * outcome)[valid], minlength=n_levels)
    den = np.bincount(codes[valid], weights=weights[valid], minlength=n_levels)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, np.nan)


def sensitivity_curve(
    nonresponder_logit: np.ndarray, response_rate: float, responder_share: float, gaps: np.ndarray
) -> np.ndarray:
    """Population favorable share if non-responders' log-odds of "favorable" differ by ``gap`` from responders'.

    ``nonresponder_logit`` is what the outcome model predicts for each non-responder *as if* they had answered
    like a responder with the same covariates (the MAR assumption, gap = 0). Adding ``gap`` to that log-odds is
    the simplest one-parameter model of selection on unobservables: gap < 0 means the silent are less favorable
    than their answering look-alikes. The result mixes the two groups by the observed response rate.
    """
    shifted = expit(nonresponder_logit[:, None] + gaps[None, :]).mean(axis=0)
    return response_rate * responder_share + (1 - response_rate) * shifted


def tipping_gap(gaps: np.ndarray, curve: np.ndarray, threshold: float = MAJORITY) -> float:
    """Gap at which the (increasing) sensitivity curve crosses ``threshold``; NaN if it never does on the grid."""
    if not curve.min() <= threshold <= curve.max():
        return float("nan")
    return float(np.interp(threshold, curve, gaps))


def manski_bounds(responder_share: float, response_rate: float) -> tuple[float, float]:
    """Worst-case bounds with no assumption about non-responders: they may all be unfavorable, or all favorable.

    The width ``1 - response_rate`` is the price of not modelling selection; it is the honest limit of what the
    data alone can say.
    """
    lower = response_rate * responder_share
    return lower, lower + (1 - response_rate)


def standardised_mean_difference(indicator: np.ndarray, weights: np.ndarray, population_mean: float) -> float:
    """(weighted responder mean - population mean) / population SD, for a 0/1 covariate indicator.

    Dividing by the population SD (not a pooled one) keeps the before/after comparison on the same scale, which
    is what matters when asking whether weighting moved the responders towards the population.
    """
    spread = np.sqrt(population_mean * (1 - population_mean))
    if spread == 0:
        return 0.0
    return float((np.average(indicator, weights=weights) - population_mean) / spread)


@dataclass(frozen=True)
class GroupCodes:
    """Integer subgroup codes per row (-1 = not in any reported group) and the level names."""

    codes: np.ndarray
    levels: list[str]


@dataclass
class Estimates:
    """Everything one fitted propensity model yields: the point estimates and the sensitivity curve."""

    ipw: float
    ipw_untrimmed: float
    naive: float
    curve: np.ndarray
    subgroups: dict[str, np.ndarray]
    ess_untrimmed: float
    ess_trimmed: float
    trim_cap: float
    tipping: float


def estimate_from_propensity(
    propensity: np.ndarray,
    responded: np.ndarray,
    outcome: np.ndarray,
    outcome_features: np.ndarray,
    groups: dict[str, GroupCodes],
    gaps: np.ndarray = DELTA_GRID,
    trim_quantile: float = TRIM_QUANTILE,
) -> Estimates:
    """Weighted favorable share, subgroup shares and the sensitivity curve from given propensities.

    Pure function of its inputs (no model fitting except the small outcome model), so the known-answer tests can
    hand it the *true* propensity and check that the truth is recovered.
    """
    use = ~np.isnan(outcome)
    weights = stabilised_weights(propensity, responded.mean())
    trimmed, cap = trim_weights(weights, weights[use], trim_quantile)

    outcome_model = LogisticRegression(C=OUTCOME_MODEL_C, max_iter=1000).fit(outcome_features[use], outcome[use])
    silent_logit = outcome_model.decision_function(outcome_features[responded == 0])
    naive = float(outcome[use].mean())
    curve = sensitivity_curve(silent_logit, float(responded.mean()), naive, gaps)

    return Estimates(
        ipw=weighted_share(outcome[use], trimmed[use]),
        ipw_untrimmed=weighted_share(outcome[use], weights[use]),
        naive=naive,
        curve=curve,
        subgroups={
            name: grouped_weighted_share(g.codes, len(g.levels), outcome, trimmed) for name, g in groups.items()
        },
        ess_untrimmed=effective_sample_size(weights[use]),
        ess_trimmed=effective_sample_size(trimmed[use]),
        trim_cap=cap,
        tipping=tipping_gap(gaps, curve),
    )


# ---------------------------------------------------------------------------------------------
# Bootstrap: the propensity model is re-fitted inside every resample
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class EstimationContext:
    """Arrays shared by the point estimate and every bootstrap resample."""

    spec: ModelSpec
    propensity_features: np.ndarray
    outcome_features: np.ndarray
    responded: np.ndarray
    outcome: np.ndarray
    groups: dict[str, GroupCodes]


def estimate_on_rows(context: EstimationContext, rows: np.ndarray) -> Estimates:
    """Fit the propensity model on ``rows`` (with repeats, for a bootstrap), then estimate on the same rows."""
    features = context.propensity_features[rows]
    responded = context.responded[rows]
    with threadpool_limits(limits=1):  # joblib already uses N_JOBS processes
        model = context.spec.factory().fit(features, responded)
        propensity = model.predict_proba(features)[:, 1]
    groups = {name: GroupCodes(g.codes[rows], g.levels) for name, g in context.groups.items()}
    return estimate_from_propensity(
        propensity, responded, context.outcome[rows], context.outcome_features[rows], groups
    )


@dataclass
class Bootstrap:
    """Stacked bootstrap draws (one row per resample)."""

    ipw: np.ndarray
    ipw_untrimmed: np.ndarray
    standardised: np.ndarray  # outcome-model standardisation = sensitivity curve at gap 0
    curve: np.ndarray
    tipping: np.ndarray
    subgroups: dict[str, np.ndarray]


def run_bootstrap(context: EstimationContext, n_boot: int = N_BOOTSTRAP, seed: int = C.SEED) -> Bootstrap:
    """Percentile-bootstrap draws; each resample has its own child seed so results do not depend on scheduling."""
    n_rows = len(context.responded)
    seeds = np.random.SeedSequence(seed).spawn(n_boot)
    zero_gap = int(np.argmin(np.abs(DELTA_GRID)))

    def one(child: np.random.SeedSequence) -> Estimates:
        rows = np.random.default_rng(child).integers(0, n_rows, n_rows)
        return estimate_on_rows(context, rows)

    draws = Parallel(n_jobs=N_JOBS)(delayed(one)(child) for child in seeds)
    return Bootstrap(
        ipw=np.array([d.ipw for d in draws]),
        ipw_untrimmed=np.array([d.ipw_untrimmed for d in draws]),
        standardised=np.array([d.curve[zero_gap] for d in draws]),
        curve=np.vstack([d.curve for d in draws]),
        tipping=np.array([d.tipping for d in draws]),
        subgroups={name: np.vstack([d.subgroups[name] for d in draws]) for name in context.groups},
    )


def percentile_interval(draws: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    """Percentile interval along axis 0, ignoring NaN draws (a resample can miss a tiny subgroup)."""
    return np.nanquantile(draws, [alpha / 2, 1 - alpha / 2], axis=0)


# ---------------------------------------------------------------------------------------------
# Analysis driver (named steps; run() only orchestrates)
# ---------------------------------------------------------------------------------------------
@dataclass
class SubgroupRow:
    """Naive (Wilson) and weighted (bootstrap) favorable share for one subgroup."""

    group: str
    level: str
    n: int
    naive: float
    naive_lo: float
    naive_hi: float
    ipw: float
    ipw_lo: float
    ipw_hi: float


@dataclass
class Analysis:
    """Everything the figures and the JSON artifact need."""

    population: Population
    scores: list[ModelScore]
    baseline_loss: float
    chosen: ModelScore
    propensity: np.ndarray
    weights_raw: np.ndarray  # stabilised, untrimmed (all supported rows)
    weights: np.ndarray  # stabilised and trimmed
    trim_cap: float
    point: Estimates
    boot: Bootstrap
    subgroup_rows: list[SubgroupRow]
    balance: pd.DataFrame
    age_benchmark_gap: float


def make_groups(population: Population) -> dict[str, GroupCodes]:
    """Subgroups reported in the results: age bands and (sufficiently common) job roles."""
    frame = population.supported
    use = population.is_outcome_unit
    age_levels = [AGE_LABEL[code] for code in sorted(AGE_LABEL)]
    age_codes = frame["age"].map({code: i for i, code in enumerate(sorted(AGE_LABEL))}).fillna(-1).astype(int)
    role_counts = frame.loc[use, ROLE_COL].value_counts()
    role_levels = role_counts[role_counts >= MIN_GROUP_N].index.tolist()
    role_codes = frame[ROLE_COL].map({role: i for i, role in enumerate(role_levels)}).fillna(-1).astype(int)
    return {"age": GroupCodes(age_codes.to_numpy(), age_levels), "role": GroupCodes(role_codes.to_numpy(), role_levels)}


def wilson_row(outcome: np.ndarray) -> tuple[int, float, float, float]:
    """(n, share, lo, hi) of the unweighted share with a Wilson interval."""
    n = len(outcome)
    lo, hi = viz.wilson_ci(outcome.sum(), n)
    return n, float(outcome.mean()), float(lo), float(hi)


def build_subgroup_rows(
    population: Population, groups: dict[str, GroupCodes], point: Estimates, boot: Bootstrap
) -> list[SubgroupRow]:
    """Combine naive Wilson and weighted bootstrap numbers for every reported subgroup level."""
    rows: list[SubgroupRow] = []
    for name, group in groups.items():
        interval = percentile_interval(boot.subgroups[name])
        for i, level in enumerate(group.levels):
            member = (group.codes == i) & population.is_outcome_unit
            n, naive, lo, hi = wilson_row(population.outcome[member])
            rows.append(
                SubgroupRow(
                    name,
                    level,
                    n,
                    naive,
                    lo,
                    hi,
                    float(point.subgroups[name][i]),
                    float(interval[0, i]),
                    float(interval[1, i]),
                )
            )
    return rows


def balance_table(population: Population, weights: np.ndarray) -> pd.DataFrame:
    """Standardised mean differences, responders vs the supported population, before and after weighting."""
    design = population.design
    use = population.is_outcome_unit
    rows = []
    for j, name in enumerate(design.names):
        column = design.onehot[:, j].astype(float)
        population_mean = float(column.mean())
        if population_mean < MIN_LEVEL_SHARE or population_mean > 1 - MIN_LEVEL_SHARE:
            continue
        rows.append(
            {
                "covariate": design.source[j],
                "level": name.split("=", 1)[1],
                "population_share": population_mean,
                "smd_before": standardised_mean_difference(column[use], np.ones(use.sum()), population_mean),
                "smd_after": standardised_mean_difference(column[use], weights[use], population_mean),
            }
        )
    return pd.DataFrame(rows)


def age_log_odds_range(subgroup_rows: list[SubgroupRow]) -> float:
    """Spread of the responders' log-odds of "favorable" across age bands: a yardstick for "how big is a gap".

    A sensitivity gap is hard to interpret in the abstract. Age is the strongest observed covariate, so a gap as
    large as the oldest-vs-youngest difference says "non-response hides something as strong as age".
    """
    shares = np.array([r.naive for r in subgroup_rows if r.group == "age" and r.n >= MIN_GROUP_N])
    return float(logit(shares.max()) - logit(shares.min()))


def run_analysis(n_boot: int = N_BOOTSTRAP) -> Analysis:
    """Fit, compare, weight, bootstrap and diagnose: all numbers, no output files."""
    population = build_population(build_analysis_frame())
    specs = candidate_specs(len(population.covariates))
    scores = [score_model(spec, population.design, population.responded) for spec in specs]
    chosen = min(scores, key=lambda s: s.log_loss)
    spec = next(s for s in specs if s.key == chosen.key)

    features = spec.features(population.design)
    fitted = spec.factory().fit(features, population.responded)
    propensity = np.clip(fitted.predict_proba(features)[:, 1], PROPENSITY_FLOOR, 1.0)
    use = population.is_outcome_unit
    weights_raw = stabilised_weights(propensity, population.responded.mean())
    weights, cap = trim_weights(weights_raw, weights_raw[use])

    groups = make_groups(population)
    context = EstimationContext(
        spec=freeze_hyperparameters(spec, fitted),
        propensity_features=features,
        outcome_features=population.design.linear_matrix,
        responded=population.responded,
        outcome=population.outcome,
        groups=groups,
    )
    point = estimate_from_propensity(
        propensity, population.responded, population.outcome, context.outcome_features, groups
    )
    boot = run_bootstrap(context, n_boot)
    subgroup_rows = build_subgroup_rows(population, groups, point, boot)
    return Analysis(
        population=population,
        scores=scores,
        baseline_loss=baseline_log_loss(population.responded),
        chosen=chosen,
        propensity=propensity,
        weights_raw=weights_raw,
        weights=weights,
        trim_cap=cap,
        point=point,
        boot=boot,
        subgroup_rows=subgroup_rows,
        balance=balance_table(population, weights),
        age_benchmark_gap=age_log_odds_range(subgroup_rows),
    )


# ---------------------------------------------------------------------------------------------
# Worst-case bounds for three nested populations
# ---------------------------------------------------------------------------------------------
@dataclass
class BoundsRow:
    """Manski bounds (point and with the Wilson interval of the responder share) for one population definition."""

    population: str
    n_rows: int
    response_rate: float
    lower: float
    upper: float
    lower_ci: float
    upper_ci: float


def bounds_rows(analysis: Analysis) -> list[BoundsRow]:
    """Bounds for: everyone in the export, rows with positive response probability, rows that reached AI section.

    Narrower populations have a higher response rate and therefore tighter bounds. The comparison shows how much
    of the uncertainty comes from people who never reached the question versus people who skipped it.
    """
    population = analysis.population
    everyone = population.all_rows
    definitions = {
        "Everyone in the export": everyone,
        "Gave a country (positive response probability)": population.supported,
        "Reached the AI section": everyone[everyone["in_ai_branch"] == 1],
    }
    naive = analysis.point.naive
    use = population.is_outcome_unit
    ci_lo, ci_hi = viz.wilson_ci(int(population.outcome[use].sum()), int(use.sum()))
    rows = []
    for label, frame in definitions.items():
        rate = float(frame[RESPONDED].mean())
        lower, upper = manski_bounds(naive, rate)
        rows.append(
            BoundsRow(
                label,
                len(frame),
                rate,
                lower,
                upper,
                manski_bounds(float(ci_lo), rate)[0],
                manski_bounds(float(ci_hi), rate)[1],
            )
        )
    return rows


# ---------------------------------------------------------------------------------------------
# Figures: one small function each, sharing the helpers below
# ---------------------------------------------------------------------------------------------
def _percent_axis(ax: plt.Axes, axis: str = "x") -> None:
    """Format an axis of proportions as percentages."""
    formatter = plt.FuncFormatter(lambda value, _: f"{100 * value:.0f}%")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(formatter)


def _finish(fig: Figure, name: str, title: str, subtitle: str) -> str:
    """Title (states the finding, wrapped to the figure width), subtitle and provenance footer, then save."""
    width, height = fig.get_size_inches()
    lines = textwrap.wrap(title, width=int(width * TITLE_CHARS_PER_INCH))
    fig.suptitle(
        "\n".join(lines),
        x=0.0,
        ha="left",
        va="bottom",
        fontsize=13,
        fontweight="bold",
        y=1.0 + (0.28 + 0.22 * (len(lines) - 1)) / height,
    )
    return viz.save(fig, name, subtitle=subtitle)


def _signed_points(delta: float) -> str:
    return f"{100 * delta:+.1f} pts"


def _interval_text(estimate: float, lo: float, hi: float) -> str:
    return f"{viz.pct(estimate, 1)} [{viz.pct(lo, 1)}, {viz.pct(hi, 1)}]"


def _dot_with_interval(
    ax: plt.Axes,
    y: float,
    estimate: float,
    lo: float,
    hi: float,
    color: str,
    marker: str = "o",
    label: str | None = None,
    size: float = 7,
) -> None:
    ax.errorbar(
        estimate,
        y,
        xerr=[[estimate - lo], [hi - estimate]],
        fmt=marker,
        color=color,
        markersize=size,
        capsize=3,
        elinewidth=1.8,
        label=label,
    )


def figure_response_rates(analysis: Analysis) -> str:
    """Response rate by covariate group: shows who answers (and that dropping out early is the big effect)."""
    population = analysis.population
    cats, responded = population.all_categories, population.all_rows[RESPONDED].to_numpy()
    overall = responded.mean()
    panels = {"age": "Age", "Employment": "Employment", "CodeMain": "Role in coding", "Country": "Country"}
    sizes = {col: cats[col].nunique() for col in panels}
    fig = plt.figure(figsize=(12.5, 9.5))
    grid = fig.add_gridspec(
        3, 2, height_ratios=[sizes["age"], sizes["Employment"], sizes["CodeMain"]], hspace=0.55, wspace=1.0
    )
    axes = {
        "age": fig.add_subplot(grid[0, 0]),
        "Employment": fig.add_subplot(grid[1, 0]),
        "CodeMain": fig.add_subplot(grid[2, 0]),
        "Country": fig.add_subplot(grid[:, 1]),
    }
    for col, ax in axes.items():
        table = pd.DataFrame({"level": cats[col], "r": responded}).groupby("level")["r"].agg(["sum", "size"])
        table["rate"] = table["sum"] / table["size"]
        table = table.sort_values("rate")
        lo, hi = viz.wilson_ci(table["sum"].to_numpy(), table["size"].to_numpy())
        positions = np.arange(len(table))
        ax.errorbar(
            table["rate"],
            positions,
            xerr=[table["rate"] - lo, hi - table["rate"]],
            fmt="o",
            color=viz.BLUE,
            capsize=2.5,
            markersize=5,
        )
        ax.axvline(overall, color=viz.RED, linestyle="--", linewidth=1.3)
        labels = [
            f"{_short(level, RESPONSE_LABEL_LIMIT)}  (n={n:,})"
            for level, n in zip(table.index, table["size"], strict=False)
        ]
        ax.set_yticks(positions, labels)
        ax.set_title(panels[col], fontsize=11)
        ax.set_xlim(0, 1)
        _percent_axis(ax)
        ax.set_xlabel("Share who gave a usable sentiment answer (95% Wilson CI)")
    axes["Country"].text(overall + 0.01, -0.9, f"overall {viz.pct(overall, 1)}", color=viz.RED, fontsize=9)
    low, high = _group_rate_range(cats, responded)
    return _finish(
        fig,
        "fig_sel_01_response_rates",
        f"Who answers the sentiment question: group response rates run from {viz.pct(low)} to {viz.pct(high)}"
        + (", and nobody without a country ever answered" if low == 0 else ""),
        f"{len(responded):,} respondents; dashed line = overall response rate "
        f"({viz.pct(overall, 1)}); groups with fewer than {MIN_GROUP_N} respondents are not used in the title range",
    )


def _short(level: str, limit: int = LABEL_LIMIT) -> str:
    return level if len(level) <= limit else level[: limit - 1] + "…"


def _group_rate_range(cats: pd.DataFrame, responded: np.ndarray) -> tuple[float, float]:
    """Lowest and highest response rate among well-populated groups (headline range, computed not asserted)."""
    rates = []
    for col in cats.columns:
        table = pd.DataFrame({"level": cats[col], "r": responded}).groupby("level")["r"].agg(["mean", "size"])
        rates.append(table.loc[table["size"] >= MIN_GROUP_N, "mean"])
    combined = pd.concat(rates)
    return float(combined.min()), float(combined.max())


def figure_propensity_distribution(analysis: Analysis) -> str:
    """Propensity scores by responder status: the visual positivity/overlap check."""
    population = analysis.population
    responded = population.responded.astype(bool)
    bins = np.linspace(0, 1, 41)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.hist(
        analysis.propensity[responded],
        bins=bins,
        color=viz.BLUE,
        alpha=0.75,
        density=True,
        label=f"Answered (n={responded.sum():,})",
    )
    ax.hist(
        analysis.propensity[~responded],
        bins=bins,
        color=viz.ORANGE,
        alpha=0.75,
        density=True,
        label=f"Did not answer (n={(~responded).sum():,})",
    )
    ax.axvline(LOW_PROPENSITY, color=viz.RED, linestyle="--", linewidth=1.2)
    low_share = float((analysis.propensity[population.is_outcome_unit] < LOW_PROPENSITY).mean())
    ax.text(
        LOW_PROPENSITY + 0.01,
        ax.get_ylim()[1] * 0.55,
        f"{viz.pct(low_share, 1)} of the {int(population.is_outcome_unit.sum()):,} respondents\n"
        f"who receive a weight are below {LOW_PROPENSITY:.2f}",
        color=viz.RED,
        fontsize=9,
        va="top",
    )
    ax.set_xlabel(f"Estimated probability of answering ({analysis.chosen.label}, covariates only)")
    ax.set_ylabel("Density of respondents")
    ax.legend(loc="upper left", bbox_to_anchor=(0.2, 1.0))
    shared = analysis.propensity
    return _finish(
        fig,
        "fig_sel_02_propensity_overlap",
        f"Answerers and non-answerers overlap everywhere (answer probability {shared.min():.2f} to "
        f"{shared.max():.2f}; AUC {analysis.chosen.auc:.2f}), so re-weighting is feasible",
        f"{len(responded):,} respondents with positive response probability; densities, not counts",
    )


def _calibration_limits(responded: np.ndarray, scores: list[ModelScore]) -> tuple[float, float]:
    """Shared square axis limits that frame every decile (the 0-100% range would squash all the points)."""
    tables = [E.calibration_table(responded, s.oof) for s in scores]
    values = np.concatenate([np.concatenate([np.asarray(t["mean_pred"]), np.asarray(t["observed"])]) for t in tables])
    step = 0.1
    return max(0.0, np.floor((values.min() - 0.03) / step) * step), min(
        1.0, np.ceil((values.max() + 0.03) / step) * step
    )


def figure_calibration(analysis: Analysis) -> str:
    """Out-of-fold reliability diagrams: weights are only as good as the propensities are calibrated."""
    responded = analysis.population.responded
    palette = {"logistic": viz.BLUE, "ridge_logistic": viz.GREEN, "gradient_boosting": viz.ORANGE}
    fig, (ax_all, ax_best) = plt.subplots(1, 2, figsize=(12.5, 5.4))
    for score in analysis.scores:
        table = E.calibration_table(responded, score.oof)
        ax_all.plot(
            table["mean_pred"],
            table["observed"],
            marker="o",
            markersize=4.5,
            color=palette[score.key],
            label=f"{score.label} (ECE {score.ece:.3f})",
        )
    best = analysis.chosen
    table = E.calibration_table(responded, best.oof)
    lo, hi = viz.wilson_ci(table["observed"] * table["count"], table["count"])
    ax_best.errorbar(
        table["mean_pred"],
        table["observed"],
        yerr=[table["observed"] - lo, hi - table["observed"]],
        fmt="o",
        color=palette[best.key],
        capsize=3,
        label="Decile (95% Wilson CI)",
    )
    axis_limits = _calibration_limits(responded, analysis.scores)
    for ax in (ax_all, ax_best):
        ax.plot([0, 1], [0, 1], color=viz.MUTED, linestyle="--", linewidth=1.2, label="Perfect calibration")
        ax.set_xlim(*axis_limits)
        ax.set_ylim(*axis_limits)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Mean predicted probability of answering\n(out-of-fold, equal-count deciles)")
        ax.set_ylabel("Observed share who answered")
        _percent_axis(ax)
        _percent_axis(ax, "y")
        ax.legend(loc="lower right")
    ax_all.set_title("All three candidates", fontsize=11)
    ax_best.set_title(f"Chosen: {best.label} (calibration slope {best.calibration_slope:.2f})", fontsize=11)
    return _finish(
        fig,
        "fig_sel_03_calibration",
        f"The chosen propensity model is {'well' if best.ece <= WELL_CALIBRATED_ECE else 'poorly'} calibrated out "
        f"of fold (ECE {best.ece:.3f}, slope {best.calibration_slope:.2f})",
        f"{N_FOLDS}-fold cross-validated predictions on {len(responded):,} respondents",
    )


def _metric_limits(
    values: list[float], errors: list[float] | None, half_span: float, floor: float | None
) -> tuple[float, float]:
    """Axis limits that cover the error bars and never zoom tighter than `half_span` around the centre.

    Zooming to a 0.0001 gap would make noise look like a difference; the floor keeps the visual spread honest.
    """
    errs = errors or [0.0] * len(values)
    low = min(v - e for v, e in zip(values, errs, strict=False))
    high = max(v + e for v, e in zip(values, errs, strict=False))
    centre = (low + high) / 2
    half = max((high - low) / 2 * LOG_LOSS_AXIS_PAD, half_span)
    left = centre - half
    return (max(left, floor) if floor is not None else left), centre + half


def figure_model_comparison(analysis: Analysis) -> str:
    """Cross-validated log loss, AUC and ECE per candidate (dot plots; axes are not zoomed past the noise)."""
    scores = analysis.scores
    positions = np.arange(len(scores))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True)
    log_losses = [s.log_loss for s in scores]
    standard_errors = [s.log_loss_se for s in scores]
    # (title, values, error bars, minimum half-span of the axis, lower axis bound)
    metrics = [
        ("Log loss (lower is better)", log_losses, standard_errors, 0.0, None),
        ("ROC AUC (higher is better)", [s.auc for s in scores], None, AUC_AXIS_HALF_SPAN, None),
        (
            "Expected calibration error (lower is better)",
            [s.ece for s in scores],
            None,
            ECE_AXIS_HALF_SPAN,
            0.0,
        ),
    ]
    for ax, (title, values, errors, half_span, floor) in zip(axes, metrics, strict=False):
        for y, score, value in zip(positions, scores, values, strict=False):
            color = viz.BLUE if score.key == analysis.chosen.key else viz.GREY
            err = None if errors is None else errors[y]
            ax.errorbar(value, y, xerr=err, fmt="o", color=color, markersize=9, capsize=4, elinewidth=2)
            ax.text(value, y - 0.22, f"{value:.4f}", ha="center", va="bottom", fontsize=9)
        ax.set_xlim(*_metric_limits(values, errors, half_span, floor))
        ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=4))
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="y", visible=False)
    axes[0].set_xlabel(f"No-covariate baseline log loss = {analysis.baseline_loss:.4f}")
    axes[0].set_yticks(positions, [s.label for s in scores])
    axes[0].invert_yaxis()
    axes[0].set_ylim(len(scores) - 0.4, -0.7)
    gap = max(log_losses) - min(log_losses)
    best = scores[int(np.argmin(log_losses))]
    lead = (
        f"{best.label} has the lowest cross-validated log loss"
        if best.key == analysis.chosen.key
        else f"{analysis.chosen.label} was chosen although {best.label} has the lowest log loss"
    )
    return _finish(
        fig,
        "fig_sel_04_model_comparison",
        f"{lead}, but candidates differ by only {gap:.4f}, far below the fold-to-fold error "
        f"({max(standard_errors):.4f})",
        f"{N_FOLDS}-fold CV; log-loss bars show +/-1 standard error across folds; selected model in blue",
    )


def figure_weights(analysis: Analysis) -> str:
    """Weight distribution and effective sample size before and after trimming."""
    population = analysis.population
    use = population.is_outcome_unit
    raw = analysis.weights_raw[use]
    fig, (ax_hist, ax_ess) = plt.subplots(1, 2, figsize=(12.5, 5.0), gridspec_kw={"width_ratios": [1.5, 1]})
    bins = np.logspace(np.log10(raw.min()), np.log10(raw.max()), 50)
    ax_hist.hist(raw, bins=bins, color=viz.BLUE, alpha=0.8)
    ax_hist.set_xscale("log")
    ax_hist.set_xticks([0.8, 1, 1.5, 2, 3, 5], ["0.8", "1", "1.5", "2", "3", "5"])
    ax_hist.minorticks_off()
    ax_hist.axvline(analysis.trim_cap, color=viz.RED, linestyle="--", linewidth=1.3)
    ax_hist.text(
        analysis.trim_cap * 1.04,
        ax_hist.get_ylim()[1] * 0.9,
        f"trim at {TRIM_QUANTILE:.0%} quantile = {analysis.trim_cap:.2f}",
        color=viz.RED,
        fontsize=9,
        va="top",
    )
    ax_hist.set_xlabel("Stabilised weight (1 = typical respondent; log scale)")
    ax_hist.set_ylabel("Training-frame respondents")
    ax_hist.set_title(f"Weights range {raw.min():.2f} to {raw.max():.2f} before trimming", fontsize=11)

    n_units = int(use.sum())
    ess_share = analysis.point.ess_trimmed / n_units
    values = [n_units, analysis.point.ess_untrimmed, analysis.point.ess_trimmed]
    names = ["Respondents\n(unweighted)", "Effective n\n(untrimmed)", "Effective n\n(trimmed)"]
    bars = ax_ess.bar(names, values, color=[viz.GREY, viz.ORANGE, viz.BLUE], width=0.6)
    for bar, value in zip(bars, values, strict=False):
        ax_ess.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:,.0f}\n({value / n_units:.0%})",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )
    ax_ess.set_ylim(0, n_units * 1.18)
    ax_ess.set_ylabel("Effective number of independent respondents")
    ax_ess.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax_hist.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax_ess.grid(axis="x", visible=False)
    ax_ess.set_title("Information kept after weighting", fontsize=11)
    return _finish(
        fig,
        "fig_sel_05_weights",
        f"Weights are {'moderate' if ess_share >= MODERATE_ESS_SHARE else 'heavy'}: effective sample size stays at "
        f"{ess_share:.0%} of {n_units:,} respondents after trimming",
        "Effective n (Kish) = (sum of weights)^2 / sum of squared weights: the unweighted sample size that would "
        "give the same precision",
    )


def _overall_rows(analysis: Analysis) -> list[tuple[str, float, float, float, str]]:
    """(label, estimate, lo, hi, colour) for each way of estimating the overall favorable share."""
    boot, point = analysis.boot, analysis.point
    use = analysis.population.is_outcome_unit
    naive_lo, naive_hi = viz.wilson_ci(int(analysis.population.outcome[use].sum()), int(use.sum()))
    ipw_lo, ipw_hi = percentile_interval(boot.ipw)
    raw_lo, raw_hi = percentile_interval(boot.ipw_untrimmed)
    std_lo, std_hi = percentile_interval(boot.standardised)
    return [
        ("Naive (answerers only)\nWilson CI", point.naive, float(naive_lo), float(naive_hi), NAIVE_COLOR),
        ("IPW, stabilised + trimmed\n(main estimate, bootstrap CI)", point.ipw, ipw_lo, ipw_hi, IPW_COLOR),
        ("IPW, untrimmed\n(bootstrap CI)", point.ipw_untrimmed, raw_lo, raw_hi, viz.TEAL),
        (
            "Outcome-model standardisation\n(bootstrap CI)",
            float(point.curve[np.argmin(np.abs(DELTA_GRID))]),
            std_lo,
            std_hi,
            viz.PURPLE,
        ),
    ]


def figure_overall(analysis: Analysis) -> str:
    """Naive vs corrected overall favorable share, with three corrections as a robustness check."""
    rows = _overall_rows(analysis)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    for i, (_label, estimate, lo, hi, color) in enumerate(rows):
        _dot_with_interval(ax, i, estimate, lo, hi, color, size=8)
        ax.text(hi + 0.002, i, _interval_text(estimate, lo, hi), va="center", fontsize=9.5)
    ax.set_yticks(range(len(rows)), [row[0] for row in rows])
    ax.invert_yaxis()
    ax.axvline(rows[0][1], color=NAIVE_COLOR, linestyle=":", linewidth=1.2)
    low = min(row[2] for row in rows)
    high = max(row[3] for row in rows)
    ax.set_xlim(low - 0.01, high + 0.026)
    _percent_axis(ax)
    ax.set_xlabel("Favorable share (somewhat or very favorable) with 95% interval")
    ax.grid(axis="y", visible=False)
    shift = rows[1][1] - rows[0][1]
    within = rows[1][2] <= rows[0][1] <= rows[1][3]
    n_respondents = int(analysis.population.is_outcome_unit.sum())
    return _finish(
        fig,
        "fig_sel_06_overall",
        f"Correcting for who answered shifts the favorable share by {_signed_points(shift)} "
        f"({viz.pct(rows[0][1], 1)} naive to {viz.pct(rows[1][1], 1)} weighted), "
        f"{'within' if within else 'beyond'} the weighted 95% interval",
        f"{n_respondents:,} training-frame respondents; observed covariates only (age, country, coding role, "
        "employment); resamples re-fit the propensity model",
    )


def figure_subgroups(analysis: Analysis) -> str:
    """Naive vs weighted favorable share by age band and by job role."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.6), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 1.3})
    for ax, group, title in zip(axes, ["age", "role"], ["Age band", "Job role"], strict=False):
        rows = [r for r in analysis.subgroup_rows if r.group == group]
        if group == "role":
            rows = sorted(rows, key=lambda r: r.ipw)
        for i, row in enumerate(rows):
            _dot_with_interval(
                ax,
                i - 0.14,
                row.naive,
                row.naive_lo,
                row.naive_hi,
                NAIVE_COLOR,
                "s",
                "Naive (Wilson CI)" if i == 0 else None,
                5.5,
            )
            _dot_with_interval(
                ax,
                i + 0.14,
                row.ipw,
                row.ipw_lo,
                row.ipw_hi,
                IPW_COLOR,
                "o",
                "Weighted (bootstrap CI)" if i == 0 else None,
                6,
            )
        ax.set_yticks(range(len(rows)), [f"{_short(r.level)}  (n={r.n:,})" for r in rows])
        ax.invert_yaxis()
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Favorable share, 95% interval")
        _percent_axis(ax)
        ax.grid(axis="y", visible=False)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    largest = max((r for r in analysis.subgroup_rows if r.n >= MIN_GROUP_N), key=lambda r: abs(r.ipw - r.naive))
    within = largest.ipw_lo <= largest.naive <= largest.ipw_hi
    return _finish(
        fig,
        "fig_sel_07_subgroups",
        f"Weighting moves subgroups unevenly: the largest shift is {_signed_points(largest.ipw - largest.naive)} "
        f"for {largest.level} ({'within' if within else 'beyond'} its 95% CI)",
        f"Training-frame respondents; role groups with fewer than {MIN_GROUP_N} respondents omitted",
    )


def figure_balance(analysis: Analysis) -> str:
    """Love plot: standardised mean differences of covariate levels before and after weighting."""
    table = analysis.balance.assign(abs_before=lambda t: t["smd_before"].abs())
    table = table.sort_values("abs_before", ascending=False).head(25).sort_values("abs_before")
    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    positions = np.arange(len(table))
    ax.hlines(positions, table["smd_before"], table["smd_after"], color=viz.GRID, linewidth=2)
    ax.scatter(table["smd_before"], positions, color=viz.ORANGE, s=42, label="Before weighting", zorder=3)
    ax.scatter(table["smd_after"], positions, color=viz.BLUE, s=42, label="After weighting", zorder=3)
    ax.axvspan(-SMD_THRESHOLD, SMD_THRESHOLD, color=viz.GREEN, alpha=0.10, label=f"|SMD| < {SMD_THRESHOLD}")
    ax.axvline(0, color=viz.MUTED, linewidth=1)
    ax.set_yticks(
        positions, [f"{COVARIATE_NAME.get(r.covariate, r.covariate)}: {_short(r.level)}" for r in table.itertuples()]
    )
    ax.set_xlabel("Standardised mean difference, responders minus all rows with positive response probability")
    ax.legend(loc="lower right")
    all_before = analysis.balance["smd_before"].abs().max()
    all_after = analysis.balance["smd_after"].abs().max()
    lead = (
        "Responders already resembled the population on observed covariates"
        if all_before < SMD_THRESHOLD
        else "Responders differed from the population on observed covariates"
    )
    return _finish(
        fig,
        "fig_sel_08_balance",
        f"{lead}; weighting cuts the largest |SMD| from {all_before:.2f} to {all_after:.2f}",
        f"25 levels with the largest raw imbalance shown (of {len(analysis.balance)} common levels); "
        "orange = unweighted responders, blue = after inverse-propensity weighting",
    )


def figure_tipping_point(analysis: Analysis) -> str:
    """Population favorable share as the assumed responder/non-responder log-odds gap varies."""
    boot, point = analysis.boot, analysis.point
    lo, hi = percentile_interval(boot.curve)
    fig, ax = plt.subplots(figsize=(11, 6.0))
    ax.fill_between(DELTA_GRID, lo, hi, color=SENSITIVITY_COLOR, alpha=0.22, label="95% bootstrap band")
    ax.plot(DELTA_GRID, point.curve, color=SENSITIVITY_COLOR, linewidth=2.4, label="Population favorable share")
    ax.axhline(MAJORITY, color=viz.RED, linestyle="--", linewidth=1.2)
    ax.text(DELTA_GRID[0] + 0.05, MAJORITY + 0.008, "50%: majority threshold", color=viz.RED, fontsize=9)
    ax.axhline(point.naive, color=NAIVE_COLOR, linestyle=":", linewidth=1.4)
    ax.text(
        DELTA_GRID[-1] - 0.05,
        point.naive + 0.008,
        f"naive {viz.pct(point.naive, 1)}",
        color=viz.MUTED,
        fontsize=9,
        ha="right",
    )
    ax.axvline(0, color=viz.MUTED, linewidth=1)
    zero = int(np.argmin(np.abs(DELTA_GRID)))
    ax.plot(0, point.curve[zero], "o", color=IPW_COLOR, markersize=8, zorder=4)
    ax.annotate(
        f"No hidden selection (gap 0):\n{viz.pct(point.curve[zero], 1)}",
        (0, point.curve[zero]),
        xytext=(0.5, point.curve[zero] - 0.075),
        fontsize=9.5,
        arrowprops={"arrowstyle": "-", "color": viz.MUTED},
    )
    ax.axvspan(
        -analysis.age_benchmark_gap,
        0,
        color=viz.GREY,
        alpha=0.15,
        label=f"Gap as large as oldest-vs-youngest age band ({analysis.age_benchmark_gap:.2f} log-odds)",
    )
    if not np.isnan(point.tipping):
        ax.plot(point.tipping, MAJORITY, "D", color=viz.RED, markersize=8, zorder=4)
        ax.annotate(
            f"Tipping point: gap {point.tipping:.2f}\n(odds x{np.exp(point.tipping):.2f})",
            (point.tipping, MAJORITY),
            xytext=(point.tipping + 0.4, MAJORITY - 0.045),
            fontsize=9.5,
            arrowprops={"arrowstyle": "-", "color": viz.MUTED},
        )
    ax.set_xlabel("Assumed gap in log-odds of 'favorable': non-responders minus responders with the same covariates")
    ax.set_ylabel("Favorable share of the population")
    ax.set_xlim(DELTA_GRID[0], DELTA_GRID[-1])
    _percent_axis(ax, "y")
    ax.legend(loc="upper left")
    tip = point.tipping
    verdict = (
        f"a hidden gap of {tip:.2f} log-odds (odds x{np.exp(tip):.2f}) is needed to erase the majority"
        if not np.isnan(tip)
        else "no gap on this grid erases the majority"
    )
    survives = not np.isnan(tip) and abs(tip) > analysis.age_benchmark_gap
    headline = (
        "The majority-favorable conclusion survives hidden selection as strong as the age effect"
        if survives
        else "The majority-favorable conclusion is fragile to hidden selection"
    )
    return _finish(
        fig,
        "fig_sel_09_tipping_point",
        f"{headline}: {verdict}",
        "Negative gap = people who skipped the question are less favorable than answerers who look like them",
    )


def figure_bounds(analysis: Analysis) -> str:
    """Manski worst-case bounds for three population definitions, with the naive and IPW estimates for context."""
    rows = bounds_rows(analysis)
    ipw_lo, ipw_hi = percentile_interval(analysis.boot.ipw)
    fig, ax = plt.subplots(figsize=(11.5, 4.2))
    for i, row in enumerate(rows):
        ax.hlines(i, row.lower_ci, row.upper_ci, color=BOUND_COLOR, alpha=0.30, linewidth=14)
        ax.hlines(i, row.lower, row.upper, color=BOUND_COLOR, linewidth=14)
        ax.text(
            row.lower_ci - 0.01,
            i,
            viz.pct(row.lower),
            ha="right",
            va="center",
            fontsize=9.5,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
            zorder=5,
        )
        ax.text(row.upper_ci + 0.01, i, viz.pct(row.upper), ha="left", va="center", fontsize=9.5)
    ax.axvline(
        analysis.point.naive,
        color=NAIVE_COLOR,
        linestyle=":",
        linewidth=1.4,
        label=f"Naive {viz.pct(analysis.point.naive, 1)}",
    )
    ax.axvline(MAJORITY, color=viz.RED, linestyle="--", linewidth=1.2, label="50%")
    supported_row = 1
    _dot_with_interval(
        ax,
        supported_row + 0.3,
        analysis.point.ipw,
        ipw_lo,
        ipw_hi,
        IPW_COLOR,
        "o",
        f"IPW estimate {viz.pct(analysis.point.ipw, 1)}",
        7,
    )
    ax.text(
        ipw_hi + 0.01,
        supported_row + 0.3,
        f"IPW, this population only: {_interval_text(analysis.point.ipw, ipw_lo, ipw_hi)}",
        va="center",
        fontsize=9,
    )
    ax.set_yticks(
        range(len(rows)), [f"{r.population}\nn={r.n_rows:,}, response {viz.pct(r.response_rate, 1)}" for r in rows]
    )
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    _percent_axis(ax)
    ax.set_xlabel("Favorable share with no assumption about non-responders (dark = bounds, light = + sampling error)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    widest, narrowest = rows[0], rows[-1]
    return _finish(
        fig,
        "fig_sel_10_worst_case_bounds",
        f"Without assumptions the share could be anywhere from {viz.pct(widest.lower)} to {viz.pct(widest.upper)}; "
        f"among those who reached the AI section it is {viz.pct(narrowest.lower)} to {viz.pct(narrowest.upper)}",
        "Manski bounds: every non-responder counted as unfavorable (lower) or favorable (upper)",
    )


FIGURE_FUNCTIONS = [
    figure_response_rates,
    figure_propensity_distribution,
    figure_calibration,
    figure_model_comparison,
    figure_weights,
    figure_overall,
    figure_subgroups,
    figure_balance,
    figure_tipping_point,
    figure_bounds,
]


# ---------------------------------------------------------------------------------------------
# Artifact
# ---------------------------------------------------------------------------------------------
CAVEATS = [
    (
        "IPW corrects only for OBSERVED covariates (age, country, coding role, employment); it assumes answering is "
        "unrelated to sentiment once those are accounted for, which cannot be tested from the data."
    ),
    (
        "Respondents with no country answer never answered (response probability 0), so no weighting can represent "
        "them; the weighted population is the respondents who gave a country. They enter only through the Manski "
        "bounds."
    ),
    (
        "The survey itself is a self-selected sample of Stack Overflow users; the corrected share describes that "
        "respondent pool, not all developers."
    ),
    "'Not sure' answers are treated as non-responses for the favorable share, as in the modelling frame.",
    "The sensitivity gap is a single-parameter stress test, not an estimate of the true selection mechanism.",
    "Observational survey data: associations here are not causal effects.",
]


def _round(value: float, digits: int = 4) -> float | None:
    """Round for JSON; NaN becomes null rather than the invalid token NaN."""
    return None if value is None or np.isnan(value) else round(float(value), digits)


def build_artifact(analysis: Analysis, figures: list[str]) -> dict:
    """Plain numbers and short strings for the report to read."""
    population, point, boot = analysis.population, analysis.point, analysis.boot
    use = population.is_outcome_unit
    ipw_lo, ipw_hi = percentile_interval(boot.ipw)
    tip_lo, tip_hi = percentile_interval(boot.tipping)
    propensity_use = analysis.propensity[use]
    return {
        "population": {
            "rows_total": len(population.all_rows),
            "rows_weighted_population": len(population.supported),
            "responders": int(population.responded.sum()),
            "response_rate": _round(population.responded.mean()),
            "outcome_units_train_respondents": int(use.sum()),
            "covariates": population.covariates,
            "positivity_exclusions": population.violations,
        },
        "propensity_models": [
            {
                "model": s.key,
                "log_loss": _round(s.log_loss, 5),
                "log_loss_se": _round(s.log_loss_se, 5),
                "brier": _round(s.brier, 5),
                "auc": _round(s.auc),
                "ece": _round(s.ece, 5),
                "calibration_slope": _round(s.calibration_slope, 3),
            }
            for s in analysis.scores
        ],
        "baseline_log_loss": _round(analysis.baseline_loss, 5),
        "chosen_model": analysis.chosen.key,
        "overlap": {
            "propensity_min": _round(propensity_use.min()),
            "propensity_p01": _round(np.quantile(propensity_use, 0.01)),
            "propensity_median": _round(np.median(propensity_use)),
            "share_below_low_propensity": _round((propensity_use < LOW_PROPENSITY).mean()),
            "low_propensity_threshold": LOW_PROPENSITY,
        },
        "weights": {
            "max_untrimmed": _round(analysis.weights_raw[use].max(), 3),
            "trim_cap": _round(analysis.trim_cap, 3),
            "ess_untrimmed": _round(point.ess_untrimmed, 1),
            "ess_trimmed": _round(point.ess_trimmed, 1),
            "ess_share_trimmed": _round(point.ess_trimmed / use.sum(), 3),
        },
        "favorable_share": {
            "naive": _round(point.naive),
            "ipw": _round(point.ipw),
            "ipw_ci": [_round(ipw_lo), _round(ipw_hi)],
            "ipw_untrimmed": _round(point.ipw_untrimmed),
            "ipw_untrimmed_ci": [_round(v) for v in percentile_interval(boot.ipw_untrimmed)],
            "outcome_standardisation": _round(point.curve[np.argmin(np.abs(DELTA_GRID))]),
            "shift_points": _round(100 * (point.ipw - point.naive), 2),
            "bootstrap_resamples": len(boot.ipw),
            "ci_method": "percentile bootstrap, propensity model re-fitted in every resample",
        },
        "subgroups": [
            r.__dict__ | {k: _round(v) for k, v in r.__dict__.items() if isinstance(v, float)}
            for r in analysis.subgroup_rows
        ],
        "balance": {
            "max_abs_smd_before": _round(analysis.balance["smd_before"].abs().max(), 3),
            "max_abs_smd_after": _round(analysis.balance["smd_after"].abs().max(), 3),
            "levels_above_threshold_before": int((analysis.balance["smd_before"].abs() > SMD_THRESHOLD).sum()),
            "levels_above_threshold_after": int((analysis.balance["smd_after"].abs() > SMD_THRESHOLD).sum()),
        },
        "sensitivity": {
            "gap_definition": "log-odds of favorable, non-responders minus responders with identical covariates",
            "share_at_gap_0": _round(point.curve[np.argmin(np.abs(DELTA_GRID))]),
            "tipping_gap_majority": _round(point.tipping, 3),
            "tipping_gap_ci": [_round(tip_lo, 3), _round(tip_hi, 3)],
            "tipping_odds_ratio": _round(np.exp(point.tipping), 3),
            "age_band_log_odds_range": _round(analysis.age_benchmark_gap, 3),
            "curve": {"gap": DELTA_GRID[::5].tolist(), "share": [_round(v) for v in point.curve[::5]]},
        },
        "manski_bounds": [
            r.__dict__ | {k: _round(v) for k, v in r.__dict__.items() if isinstance(v, float)}
            for r in bounds_rows(analysis)
        ],
        "figures": figures,
        "caveats": CAVEATS,
    }


def run() -> dict:
    """Run the whole selection analysis, write figures and ``artifacts/selection.json``, return the artifact."""
    analysis = run_analysis()
    figures = [func(analysis).split("/")[-1].removesuffix(".png") for func in FIGURE_FUNCTIONS]
    artifact = build_artifact(analysis, figures)
    C.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (C.ARTIFACTS / "selection.json").write_text(json.dumps(artifact, indent=2))
    return artifact


if __name__ == "__main__":
    # Re-import under the package name: worker processes cannot unpickle classes defined in ``__main__``.
    from devsurvey.selection import run as run_selection

    print(run_selection())
