"""Observational causal-style analysis: does AI-use context move the odds of a favorable sentiment?

Questions
---------
* **T1 (organisational expectation).** Among respondents whose employer either *expects or measures* AI use, versus
  those where use is *optional or limited to approved tools*, does the probability of favorable sentiment differ
  after adjusting for who works in such organisations?
* **T2 (heavy daily use).** Does using AI for two or more hours a day, versus less, differ in the probability of a
  favorable sentiment after adjusting for who becomes a heavy user?

Method
------
Both are binary "treatments" with a binary outcome (``favorable``), analysed on the *training split only* and only on
rows where the treatment is defined. The estimand is the average treatment effect (ATE) on the risk-difference scale,
in percentage points. Adjustment uses **pre-treatment context only** (age, country, main language, employment,
IC/manager track, role, coding and work experience, organisation size, industry, work setting). Job satisfaction,
usage, trust and every other attitude are deliberately excluded because they may be consequences of the treatment,
and adjusting for a consequence biases the estimate.

Four estimators are compared: the naive difference, regression adjustment (g-computation), Hajek inverse-probability
weighting (IPW) and the **cross-fitted augmented IPW (AIPW, doubly robust) estimator**, each with a gradient-boosting
and a logistic nuisance model. AIPW is the primary estimator because it stays consistent when either the propensity
or the outcome model is right, and cross-fitting lets flexible learners be used without over-fitting bias.
Intervals are influence-function (sandwich) intervals. Diagnostics cover propensity overlap, covariate balance,
trimming sensitivity, **E-values** for unmeasured confounding, a **negative-control outcome** (age), a **permuted
placebo exposure**, and heterogeneity through a cross-fitted **DR-learner** with subgroup and calibration checks.

Assumptions (all untestable from these data, hence the heavy caveats in the artifact)
------------------------------------------------------------------------------------
Conditional exchangeability given the listed confounders (no unmeasured confounding), positivity (every kind of
respondent could be in either arm), consistency, no interference between respondents, and no reverse causation.
Sentiment and treatment are measured in the same survey, so the second and fourth assumptions are especially fragile.
Read every number as an *adjusted association*, not as the effect of a policy or habit.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy import stats
from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits

from . import config as C
from . import evaluate as E
from . import features as F
from . import pipeline as P
from . import viz

# --- compute and cross-fitting -------------------------------------------------------------------------------------
MAX_WORKERS = 2  # shared machine: cap BLAS/OpenMP threads
N_FOLDS = 5
LEARNERS = ("gbm", "logit")
PRIMARY_LEARNER = "gbm"  # fixed before looking at results: flexible nuisances, protected by cross-fitting

# --- estimation ------------------------------------------------------------------------------------------------------
ALPHA = 0.05
Z_CRIT = float(stats.norm.ppf(1 - ALPHA / 2))
MIN_PROPENSITY = 0.01  # clip so a single near-zero propensity cannot dominate the weights
TRIM_GRID = (0.0, 0.02, 0.05, 0.10, 0.15)  # propensity trimming thresholds for the sensitivity study
OVERLAP_BAND = (0.05, 0.95)  # a propensity outside this band signals thin overlap
THIN_OVERLAP_SHARE = 0.05  # more than this share outside the band: call overlap thin
PP = 100.0  # probabilities are reported as percentage points

# --- treatment definitions -------------------------------------------------------------------------------------------
ORG_EXPECTS = (
    "My organization expects some employees to use AI tools for certain types of work",
    "My organization measures or evaluates AI use as part of employee or team performance",
)
ORG_OPTIONAL = (
    "AI use is mostly optional and left up to individuals",
    "My organization provides approved AI tools and guidance for how to use them",
)
HEAVY_DAILY_LEVEL = 4  # ai_daily >= 4 means two or more hours per day

# --- confounders ------------------------------------------------------------------------------------------------------
CONFOUNDERS = [
    "age",
    "Country",
    "CodeMain",
    "Employment",
    "ICorPM",
    "Role",
    "years_code",
    "work_exp",
    "org_size",
    "Industry",
    "WorkSetting",
]
AGE_COLUMN = "age"
NCO_AGE_LEVEL = 4  # negative-control outcome: aged 35 or older (age bucket >= 4)
MIN_LEVEL_SHARE = 0.01  # love plot: ignore categorical levels rarer than this (their SMDs are pure noise)
SMD_THRESHOLD = 0.10  # conventional "balanced" cut-off

# --- nuisance learner settings -----------------------------------------------------------------------------------
GBM_PARAMS = {
    "max_iter": 250,
    "learning_rate": 0.05,
    "max_depth": 3,
    "min_samples_leaf": 40,
    "l2_regularization": 1.0,
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 15,
}
CATE_PARAMS = {
    "max_iter": 120,
    "learning_rate": 0.05,
    "max_depth": 2,
    "min_samples_leaf": 150,
    "l2_regularization": 5.0,
}
LOGIT_C = 0.2  # moderate L2 shrinkage over the one-hot design

# --- heterogeneity ---------------------------------------------------------------------------------------------------
EXPERIENCE_EDGES = (0, 2, 5, 10, 20, np.inf)
EXPERIENCE_LABELS = ("<2 yrs", "2-4 yrs", "5-9 yrs", "10-19 yrs", "20+ yrs")
MIN_GROUP_N = 150  # smaller subgroups give intervals too wide to read
CALIBRATION_BINS = 5
N_PLACEBO_DRAWS = 20


@dataclass(frozen=True)
class TreatmentSpec:
    """One exposure contrast: its label, its plain-language reading and how to derive the 0/1/NaN indicator."""

    key: str
    title: str
    contrast: str
    treated_phrase: str
    comparison_phrase: str
    define: Callable[[pd.DataFrame], pd.Series]


def define_org_expectation(df: pd.DataFrame) -> pd.Series:
    """1 = organisation expects or measures AI use, 0 = optional or approved-tools-only, NaN = anything else.

    The remaining answers (teams encourage, not sure, no AI use) are neither clearly "mandate" nor clearly
    "optional", so leaving them out sharpens the contrast instead of diluting it.
    """
    treated = df["AIUse"].isin(ORG_EXPECTS)
    control = df["AIUse"].isin(ORG_OPTIONAL)
    return pd.Series(np.where(treated, 1.0, np.where(control, 0.0, np.nan)), index=df.index)


def define_heavy_use(df: pd.DataFrame) -> pd.Series:
    """1 = two or more hours of AI use per day, 0 = lighter use (including none), NaN = not answered."""
    daily = df["ai_daily"]
    return (daily >= HEAVY_DAILY_LEVEL).astype(float).where(daily.notna())


TREATMENTS = (
    TreatmentSpec(
        "org_expectation",
        "Org expects or measures AI use",
        "organisation expects or measures AI use vs. use is optional or limited to approved tools",
        "respondents whose organisation expects or measures AI use",
        "those where AI use is optional or limited to approved tools",
        define_org_expectation,
    ),
    TreatmentSpec(
        "heavy_use",
        "Heavy daily AI use (2+ h)",
        "2 or more hours of AI use per day vs. less than 2 hours per day",
        "respondents who use AI for 2 or more hours a day",
        "lighter users",
        define_heavy_use,
    ),
)


# =====================================================================================================================
# Confounder frame and nuisance learners
# =====================================================================================================================
def confounder_frame(df: pd.DataFrame, exclude: Sequence[str] = ()) -> pd.DataFrame:
    """Pre-treatment covariates with categoricals as pandas ``category`` (NaN kept as missing).

    Categories are fixed from the full frame, so a held-out fold never meets an unknown level, and gradient boosting
    can split on them natively. Only labels (never the outcome) are used, so there is no leakage.
    """
    columns = [c for c in CONFOUNDERS if c not in exclude]
    frame = df[columns].copy()
    for column in frame.columns:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            frame[column] = frame[column].astype("category")
    return frame


def _categories_to_object(frame: pd.DataFrame) -> pd.DataFrame:
    """Linear pipelines impute strings, so hand them plain object columns instead of pandas categories."""
    return frame.astype({c: object for c in frame.columns if isinstance(frame[c].dtype, pd.CategoricalDtype)})


def make_learner(kind: str, frame: pd.DataFrame, seed: int) -> BaseEstimator:
    """Binary-outcome nuisance model: ``gbm`` (histogram gradient boosting) or ``logit`` (L2 logistic).

    Both are used for the propensity *and* the outcome regressions so the comparison isolates flexible versus
    parametric nuisances rather than mixing the two.
    """
    if kind == "gbm":
        return HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=seed, **GBM_PARAMS)
    if kind == "logit":
        preprocess = F.linear_preprocessor(_categories_to_object(frame), list(frame.columns))
        return make_pipeline(
            FunctionTransformer(_categories_to_object), preprocess, LogisticRegression(C=LOGIT_C, max_iter=2000)
        )
    raise ValueError(f"unknown learner {kind!r}")


@dataclass
class Nuisances:
    """Out-of-fold propensity and arm-specific outcome predictions, one value per row."""

    propensity: np.ndarray
    mu0: np.ndarray
    mu1: np.ndarray

    @property
    def clipped_propensity(self) -> np.ndarray:
        return np.clip(self.propensity, MIN_PROPENSITY, 1 - MIN_PROPENSITY)


def cross_fit(frame: pd.DataFrame, arm: np.ndarray, outcome: np.ndarray, kind: str, seed: int) -> Nuisances:
    """Cross-fitted nuisances: every row is predicted by models that never saw it.

    Cross-fitting (Chernozhukov et al., 2018) removes the over-fitting bias that would otherwise arise when a flexible
    learner is evaluated on its own training rows, which is what allows gradient boosting inside a root-n estimator.
    Folds are stratified on arm x outcome so each fold sees both arms and both outcomes.
    """
    n = len(arm)
    propensity, mu0, mu1 = np.zeros(n), np.zeros(n), np.zeros(n)
    folds = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
    for train, test in folds.split(frame, 2 * arm + outcome):
        train_frame, test_frame = frame.iloc[train], frame.iloc[test]
        propensity[test] = make_learner(kind, frame, seed).fit(train_frame, arm[train]).predict_proba(test_frame)[:, 1]
        for value, target in ((0, mu0), (1, mu1)):
            idx = train[arm[train] == value]
            model = make_learner(kind, frame, seed).fit(frame.iloc[idx], outcome[idx])
            target[test] = model.predict_proba(test_frame)[:, 1]
    return Nuisances(propensity, mu0, mu1)


# =====================================================================================================================
# Estimators: every estimator is a pair of per-row scores (psi1, psi0) whose means are the potential-outcome means
# =====================================================================================================================
def regression_scores(nuis: Nuisances) -> tuple[np.ndarray, np.ndarray]:
    """g-computation: predict everyone under both arms. Consistent only if the outcome model is right."""
    return nuis.mu1, nuis.mu0


def hajek_scores(arm: np.ndarray, outcome: np.ndarray, propensity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Self-normalised (Hajek) IPW scores.

    Normalising the weights by their sum keeps the estimate inside [0, 1] and is far steadier than the raw
    Horvitz-Thompson form when a few propensities are small. With a *constant* propensity it reduces to the naive
    difference in means, so the naive estimator reuses this function and shares its influence-function interval.
    """
    scores = []
    for indicator, prop in ((arm, propensity), (1 - arm, 1 - propensity)):
        weight = indicator / prop
        mean = np.sum(weight * outcome) / np.sum(weight)
        scores.append(weight * (outcome - mean) / np.mean(weight) + mean)
    return scores[0], scores[1]


def aipw_scores(arm: np.ndarray, outcome: np.ndarray, nuis: Nuisances) -> tuple[np.ndarray, np.ndarray]:
    """Augmented IPW (doubly robust) scores: outcome-model prediction plus an inverse-weighted residual correction.

    The correction term repairs the outcome model wherever it is wrong *if* the propensity is right, and vice versa.
    The mean of each score is a potential-outcome mean; its variance gives the influence-function interval.
    """
    prop = nuis.clipped_propensity
    psi1 = nuis.mu1 + arm * (outcome - nuis.mu1) / prop
    psi0 = nuis.mu0 + (1 - arm) * (outcome - nuis.mu0) / (1 - prop)
    return psi1, psi0


@dataclass
class Effect:
    """A risk-difference estimate with its influence-function interval, all in probability units."""

    label: str
    family: str
    learner: str
    estimate: float
    se: float
    lo: float
    hi: float
    risk_ratio: float
    rr_lo: float
    rr_hi: float
    mean_treated: float
    mean_control: float

    @property
    def has_interval(self) -> bool:
        return bool(np.isfinite(self.lo))

    def as_pp(self) -> dict[str, float | str | list | None]:
        """Rounded dictionary: difference in percentage points, ratio unitless, missing intervals as null."""

        def bounds(lo: float, hi: float, scale: float, digits: int) -> list[float] | None:
            return [round(scale * lo, digits), round(scale * hi, digits)] if self.has_interval else None

        return {
            "label": self.label,
            "family": self.family,
            "learner": self.learner,
            "ate_pp": round(PP * self.estimate, 2),
            "ci_pp": bounds(self.lo, self.hi, PP, 2),
            "risk_ratio": round(self.risk_ratio, 3),
            "rr_ci": bounds(self.rr_lo, self.rr_hi, 1.0, 3),
            "mean_treated_pct": round(PP * self.mean_treated, 2),
            "mean_control_pct": round(PP * self.mean_control, 2),
        }


def effect_from_scores(
    label: str, family: str, learner: str, psi1: np.ndarray, psi0: np.ndarray, *, interval: bool = True
) -> Effect:
    """Risk difference and risk ratio with influence-function CIs from per-row potential-outcome scores.

    The ratio interval uses the delta method on log(p1/p0), whose influence function is psi1/p1 - psi0/p0.
    ``interval=False`` returns NaN limits: the plug-in score of regression adjustment omits outcome-model
    estimation error, so its influence-function interval would look far tighter than it deserves to.
    """
    n = len(psi1)
    p1, p0 = float(psi1.mean()), float(psi0.mean())
    diff = psi1 - psi0
    se = float(diff.std(ddof=1) / np.sqrt(n))
    log_rr = np.log(p1 / p0)
    log_se = float((psi1 / p1 - psi0 / p0).std(ddof=1) / np.sqrt(n))
    if not interval:
        se = log_se = np.nan
    return Effect(
        label,
        family,
        learner,
        p1 - p0,
        se,
        p1 - p0 - Z_CRIT * se,
        p1 - p0 + Z_CRIT * se,
        float(np.exp(log_rr)),
        float(np.exp(log_rr - Z_CRIT * log_se)),
        float(np.exp(log_rr + Z_CRIT * log_se)),
        p1,
        p0,
    )


def estimate_all(arm: np.ndarray, outcome: np.ndarray, nuisances: dict[str, Nuisances]) -> list[Effect]:
    """Naive, regression, IPW and AIPW estimates for each learner, naive first."""
    naive = hajek_scores(arm, outcome, np.full(len(arm), arm.mean()))
    effects = [effect_from_scores("Naive difference", "naive", "none", *naive)]
    for learner, nuis in nuisances.items():
        effects += [
            effect_from_scores(
                f"Regression ({learner})", "regression", learner, *regression_scores(nuis), interval=False
            ),
            effect_from_scores(
                f"IPW ({learner})", "ipw", learner, *hajek_scores(arm, outcome, nuis.clipped_propensity)
            ),
            effect_from_scores(f"AIPW ({learner})", "aipw", learner, *aipw_scores(arm, outcome, nuis)),
        ]
    return effects


def pick(effects: Sequence[Effect], family: str, learner: str = PRIMARY_LEARNER) -> Effect:
    """The single effect of a family/learner pair (the naive row ignores the learner)."""
    return next(e for e in effects if e.family == family and e.learner in (learner, "none"))


# =====================================================================================================================
# Sensitivity to unmeasured confounding and trimming
# =====================================================================================================================
def e_value(risk_ratio: float) -> float:
    """VanderWeele-Ding E-value: the minimum strength of association (on the risk-ratio scale) that an unmeasured
    confounder would need with BOTH treatment and outcome to fully explain away an observed risk ratio.

    Protective ratios are inverted first so the value is always at least 1.
    """
    rr = max(risk_ratio, 1 / risk_ratio)
    return float(rr + np.sqrt(rr * (rr - 1)))


def e_value_for_ci(risk_ratio: float, lo: float, hi: float) -> float:
    """E-value of the confidence limit closest to the null; exactly 1 when the interval already includes 1."""
    if lo <= 1.0 <= hi:
        return 1.0
    return e_value(lo if risk_ratio > 1 else hi)


def evalue_curve(risk_ratio: float, n_points: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Combinations (RR of confounder with treatment, RR with outcome) that would exactly explain away `risk_ratio`.

    A confounder with association strengths (x, y) can shift an estimate by at most x*y/(x+y-1), so the boundary is
    y = rr*(x-1)/(x-rr) for x > rr. Anything above and to the right of the curve is strong enough to nullify it.
    """
    rr = max(risk_ratio, 1 / risk_ratio)
    x = np.linspace(rr + 1e-3, 4 * rr + 2, n_points)
    return x, rr * (x - 1) / (x - rr)


def trimming_table(arm: np.ndarray, outcome: np.ndarray, nuis: Nuisances, grid: Sequence[float]) -> pd.DataFrame:
    """AIPW re-estimated on rows whose propensity lies in [t, 1-t], with nuisances held fixed.

    Trimming drops respondents who would almost always (or almost never) be treated, where the data barely
    constrain the contrast. If the estimate is stable as the threshold grows, thin overlap is not driving it.
    Note it changes the target population, so the numbers are not strictly comparable to the full-sample ATE.
    """
    rows = []
    prop = nuis.propensity
    for threshold in grid:
        keep = (prop >= threshold) & (prop <= 1 - threshold)
        sub = Nuisances(nuis.propensity[keep], nuis.mu0[keep], nuis.mu1[keep])
        effect = effect_from_scores("AIPW", "aipw", PRIMARY_LEARNER, *aipw_scores(arm[keep], outcome[keep], sub))
        rows.append(
            {
                "threshold": threshold,
                "n_kept": int(keep.sum()),
                "share_kept": float(keep.mean()),
                "ate_pp": PP * effect.estimate,
                "lo_pp": PP * effect.lo,
                "hi_pp": PP * effect.hi,
            }
        )
    return pd.DataFrame(rows)


# =====================================================================================================================
# Diagnostics: overlap and balance
# =====================================================================================================================
def overlap_summary(arm: np.ndarray, propensity: np.ndarray) -> dict[str, float]:
    """How well the arms overlap: cross-fit AUC, share in the thin tails and the Kish effective sample size.

    A propensity AUC near 0.5 means arms look alike on covariates; near 1 means they are separable and the
    effect rests on extrapolation. The effective sample size shows how much information the weights throw away.
    """
    prop = np.clip(propensity, MIN_PROPENSITY, 1 - MIN_PROPENSITY)
    weights = arm / prop + (1 - arm) / (1 - prop)
    return {
        "propensity_auc": round(float(roc_auc_score(arm, propensity)), 3),
        "share_outside_band": round(float(((propensity < OVERLAP_BAND[0]) | (propensity > OVERLAP_BAND[1])).mean()), 4),
        "min_propensity": round(float(propensity.min()), 4),
        "max_propensity": round(float(propensity.max()), 4),
        "effective_n_ratio": round(float(weights.sum() ** 2 / np.sum(weights**2) / len(arm)), 3),
        "max_weight_share": round(float(weights.max() / weights.sum()), 5),
    }


def weighted_smd(values: np.ndarray, arm: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Standardised mean difference between arms, optionally weight-adjusted, in pooled *unweighted* SD units.

    Using the same unweighted denominator before and after weighting (Austin, 2009) keeps the two numbers comparable;
    rows with a missing value are skipped, which is why missingness itself is checked as a separate indicator.
    """
    present = ~np.isnan(values)
    w = np.ones_like(values) if weights is None else weights
    means, variances = [], []
    for value in (1, 0):
        mask = present & (arm == value)
        x = values[mask]
        means.append(np.sum(w[mask] * x) / np.sum(w[mask]))
        variances.append(x.var(ddof=1))
    pooled = np.sqrt(np.mean(variances))
    return 0.0 if pooled == 0 else float((means[0] - means[1]) / pooled)


def _indicator_columns(series: pd.Series) -> dict[str, np.ndarray]:
    """Numeric: the value (plus a missing flag if any). Categorical: one 0/1 column per sufficiently common level."""
    if pd.api.types.is_numeric_dtype(series):
        columns = {"value": series.to_numpy(float)}
        if series.isna().any():
            columns["missing"] = series.isna().to_numpy(float)
        return columns
    labels = series.astype(object).where(series.notna(), "missing")
    shares = labels.value_counts(normalize=True)
    return {str(level): (labels == level).to_numpy(float) for level in shares[shares >= MIN_LEVEL_SHARE].index}


def balance_table(frame: pd.DataFrame, arm: np.ndarray, weights: dict[str, np.ndarray]) -> pd.DataFrame:
    """Largest absolute SMD over each covariate's levels, before weighting and under each weighting scheme.

    One row per original covariate (the worst level) keeps the love plot readable while still catching any single
    category that remains imbalanced.
    """
    rows = []
    for column in frame.columns:
        indicators = _indicator_columns(frame[column])
        row = {"covariate": column, "before": max(abs(weighted_smd(x, arm)) for x in indicators.values())}
        for name, w in weights.items():
            row[name] = max(abs(weighted_smd(x, arm, w)) for x in indicators.values())
        rows.append(row)
    return pd.DataFrame(rows)


def ate_weights(arm: np.ndarray, nuis: Nuisances) -> np.ndarray:
    """Inverse-probability ATE weights from the clipped cross-fit propensity."""
    prop = nuis.clipped_propensity
    return arm / prop + (1 - arm) / (1 - prop)


# =====================================================================================================================
# Heterogeneity: DR-learner
# =====================================================================================================================
def subgroup_effects(psi: np.ndarray, groups: pd.Series, overall: float, min_n: int = MIN_GROUP_N) -> pd.DataFrame:
    """Doubly robust subgroup effects: the mean AIPW pseudo-outcome per group, with a Holm-adjusted test vs overall.

    The mean of the pseudo-outcome within a group is itself an AIPW estimate for that group, so the CI inherits the
    doubly robust guarantees. Testing each group against the *overall* effect (not against zero) asks whether the
    group differs from the rest, and Holm correction accounts for the number of groups examined.
    """
    rows = []
    labels = groups.reset_index(drop=True)
    ordered = labels.cat.categories if isinstance(labels.dtype, pd.CategoricalDtype) else labels.dropna().unique()
    for group in ordered:
        scores = psi[(labels == group).to_numpy()]
        if len(scores) < min_n:
            continue
        se = float(scores.std(ddof=1) / np.sqrt(len(scores)))
        mean = float(scores.mean())
        p_value = float(2 * stats.norm.sf(abs(mean - overall) / se)) if se > 0 else 1.0
        rows.append(
            {
                "group": group,
                "n": len(scores),
                "ate_pp": PP * mean,
                "lo_pp": PP * (mean - Z_CRIT * se),
                "hi_pp": PP * (mean + Z_CRIT * se),
                "p_vs_overall": p_value,
            }
        )
    table = pd.DataFrame(rows)
    if not table.empty:
        table["p_holm"] = E.holm_adjust(table["p_vs_overall"].tolist())
    return table


def experience_bands(work_exp: pd.Series) -> pd.Series:
    """Professional-experience bands (years of paid work), NaN where experience is unknown."""
    return pd.cut(work_exp, bins=list(EXPERIENCE_EDGES), labels=list(EXPERIENCE_LABELS), right=False)


def dr_learner_cate(frame: pd.DataFrame, psi: np.ndarray, seed: int) -> np.ndarray:
    """Cross-fitted DR-learner: regress the AIPW pseudo-outcome on covariates to get a per-respondent effect.

    The pseudo-outcome is an unbiased (but very noisy) per-row stand-in for the individual effect, so a shallow,
    strongly regularised boosting model is used to extract only the signal that is stable across folds.
    """
    tau = np.zeros(len(psi))
    for train, test in KFold(N_FOLDS, shuffle=True, random_state=seed).split(frame):
        model = HistGradientBoostingRegressor(categorical_features="from_dtype", random_state=seed, **CATE_PARAMS)
        tau[test] = model.fit(frame.iloc[train], psi[train]).predict(frame.iloc[test])
    return tau


def calibration_slope(psi: np.ndarray, tau_hat: np.ndarray) -> tuple[float, float, float]:
    """Best-linear-predictor slope of the pseudo-outcome on the predicted effect, with HC1 SE and p-value.

    Slope 1 means predicted effects are calibrated; slope 0 means the model finds no real heterogeneity; a slope
    above 0 with a tight interval is evidence that the ranking carries genuine signal (Chernozhukov et al., 2018).
    """
    design = sm.add_constant(tau_hat)
    fit = sm.OLS(psi, design).fit(cov_type="HC1")
    return float(fit.params[1]), float(fit.bse[1]), float(fit.pvalues[1])


def cate_calibration_table(psi: np.ndarray, tau_hat: np.ndarray, n_bins: int = CALIBRATION_BINS) -> pd.DataFrame:
    """Mean predicted effect versus mean pseudo-outcome (observed effect) within quantile bins of the prediction."""
    bins = pd.qcut(pd.Series(tau_hat).rank(method="first"), n_bins, labels=False)
    rows = []
    for index in range(n_bins):
        mask = (bins == index).to_numpy()
        se = float(psi[mask].std(ddof=1) / np.sqrt(mask.sum()))
        rows.append(
            {
                "bin": index + 1,
                "n": int(mask.sum()),
                "predicted_pp": PP * float(tau_hat[mask].mean()),
                "observed_pp": PP * float(psi[mask].mean()),
                "se_pp": PP * se,
            }
        )
    return pd.DataFrame(rows)


# =====================================================================================================================
# Negative controls
# =====================================================================================================================
def negative_control_outcome(df: pd.DataFrame, treatment: pd.Series, seed: int) -> list[Effect]:
    """Re-run AIPW with *age 35+* as the outcome, adjusting for everything except age.

    Treatment cannot change a person's age, so a non-zero "effect" can only come from residual confounding: age
    shapes who works where and who adopts AI, and the other covariates only partly proxy it. A near-zero result is
    reassuring about the adjustment set, but it is a weak check because experience columns stand in for age.
    """
    rows = df.loc[treatment.notna() & df[AGE_COLUMN].notna()]
    arm = treatment.loc[rows.index].to_numpy(float)
    outcome = (rows[AGE_COLUMN] >= NCO_AGE_LEVEL).to_numpy(float)
    frame = confounder_frame(rows, exclude=[AGE_COLUMN])
    effects = []
    for learner in LEARNERS:
        nuis = cross_fit(frame, arm, outcome, learner, seed)
        effects.append(
            effect_from_scores(
                f"Negative-control outcome: age 35+ ({learner})", "nco", learner, *aipw_scores(arm, outcome, nuis)
            )
        )
    return effects


def placebo_exposure(
    frame: pd.DataFrame, arm: np.ndarray, outcome: np.ndarray, seed: int, n_draws: int = N_PLACEBO_DRAWS
) -> dict[str, float]:
    """Permute the treatment labels and re-estimate: the true effect is exactly zero by construction.

    This audits the *estimation pipeline* (not the confounding assumption): across draws the mean estimate should sit
    near zero and roughly 5% of intervals should exclude zero. Logistic nuisances keep the loop fast.
    """
    rng = np.random.default_rng(seed)
    estimates, excluded = [], 0
    for draw in range(n_draws):
        permuted = rng.permutation(arm)
        nuis = cross_fit(frame, permuted, outcome, "logit", seed + draw)
        effect = effect_from_scores("placebo", "placebo", "logit", *aipw_scores(permuted, outcome, nuis))
        estimates.append(effect.estimate)
        excluded += int(effect.lo > 0 or effect.hi < 0)
    return {
        "n_draws": n_draws,
        "mean_estimate_pp": round(PP * float(np.mean(estimates)), 3),
        "sd_estimate_pp": round(PP * float(np.std(estimates, ddof=1)), 3),
        "share_ci_excluding_zero": round(excluded / n_draws, 3),
    }


# =====================================================================================================================
# One treatment, end to end
# =====================================================================================================================
@dataclass
class Analysis:
    """Everything computed for one treatment contrast; figures and the artifact both read from it."""

    spec: TreatmentSpec
    frame: pd.DataFrame
    arm: np.ndarray
    outcome: np.ndarray
    nuisances: dict[str, Nuisances]
    effects: list[Effect]
    overlap: dict[str, dict[str, float]]
    balance: pd.DataFrame
    trimming: pd.DataFrame
    experience: pd.DataFrame
    roles: pd.DataFrame
    calibration: pd.DataFrame
    calibration_fit: dict[str, float]
    nco: list[Effect]
    placebo: dict[str, float]
    sample: dict[str, float] = field(default_factory=dict)

    @property
    def primary(self) -> Effect:
        return pick(self.effects, "aipw")

    @property
    def naive(self) -> Effect:
        return pick(self.effects, "naive")


def analyse(spec: TreatmentSpec, train: pd.DataFrame, seed: int = C.SEED) -> Analysis:
    """Estimate, diagnose and probe one treatment contrast on the rows where the treatment is defined."""
    treatment = spec.define(train)
    rows = train.loc[treatment.notna()].reset_index(drop=True)
    arm = treatment.loc[treatment.notna()].to_numpy(float)
    outcome = rows[C.TARGET_BINARY].to_numpy(float)
    frame = confounder_frame(rows)

    nuisances = {kind: cross_fit(frame, arm, outcome, kind, seed) for kind in LEARNERS}
    effects = estimate_all(arm, outcome, nuisances)
    primary = nuisances[PRIMARY_LEARNER]
    psi1, psi0 = aipw_scores(arm, outcome, primary)
    psi = psi1 - psi0
    tau_hat = dr_learner_cate(frame, psi, seed)
    slope, slope_se, slope_p = calibration_slope(psi, tau_hat)
    overall = float(psi.mean())

    weights = {f"after_{kind}": ate_weights(arm, nuisances[kind]) for kind in LEARNERS}
    return Analysis(
        spec=spec,
        frame=frame,
        arm=arm,
        outcome=outcome,
        nuisances=nuisances,
        effects=effects,
        overlap={kind: overlap_summary(arm, nuisances[kind].propensity) for kind in LEARNERS},
        balance=balance_table(frame, arm, weights),
        trimming=trimming_table(arm, outcome, primary, TRIM_GRID),
        experience=subgroup_effects(psi, experience_bands(rows["work_exp"]), overall),
        roles=subgroup_effects(psi, rows["Role"], overall),
        calibration=cate_calibration_table(psi, tau_hat),
        calibration_fit={
            "slope": slope,
            "slope_se": slope_se,
            "slope_p": slope_p,
            "sd_predicted_pp": PP * float(tau_hat.std()),
        },
        nco=negative_control_outcome(rows, treatment.loc[treatment.notna()].reset_index(drop=True), seed),
        placebo=placebo_exposure(frame, arm, outcome, seed),
        sample={
            "n": len(rows),
            "n_treated": int(arm.sum()),
            "n_control": int(len(arm) - arm.sum()),
            "favorable_rate_pct": round(PP * float(outcome.mean()), 2),
        },
    )


# =====================================================================================================================
# Plain-language interpretation
# =====================================================================================================================
NCO_RELATIVE_FLAG = 0.25  # a placebo gap above this share of the main estimate is not "reassuringly small"


def _signed(value: float) -> str:
    """One-decimal signed number that never prints a negative zero."""
    return f"{round(value, 1) + 0.0:+.1f}"


def _direction(effect: Effect) -> str:
    """Whether the interval places the effect above, below or on both sides of zero."""
    if effect.lo > 0:
        return "higher"
    if effect.hi < 0:
        return "lower"
    return "not clearly different"


def _negative_control_reading(main: Effect, placebo: Effect) -> str:
    """Judge the placebo gap against zero and against the size of the main estimate."""
    if placebo.lo > 0 or placebo.hi < 0:
        return (
            "is clearly non-zero, so confounding by age-related factors remains and the adjusted estimate "
            "deserves less trust"
        )
    if abs(placebo.estimate) >= NCO_RELATIVE_FLAG * abs(main.estimate):
        share = abs(placebo.estimate / main.estimate)
        return (
            f"is not statistically distinguishable from zero, but it is {share:.0%} of the main estimate, so "
            f"residual confounding of a comparable size cannot be ruled out"
        )
    return "is close to zero next to the main estimate, which is reassuring though only a weak check"


def interpret(analysis: Analysis) -> dict[str, str]:
    """Plain-language readings of one analysis. Wording stays associational: nothing here claims causation."""
    spec, primary, naive = analysis.spec, analysis.primary, analysis.naive
    placebo = pick(analysis.nco, "nco")
    rr = primary.risk_ratio
    e_point = e_value(rr)
    e_ci = e_value_for_ci(rr, primary.rr_lo, primary.rr_hi)
    direction = _direction(primary)
    ci = f"{_signed(PP * primary.lo)} to {_signed(PP * primary.hi)}"
    if direction == "not clearly different":
        headline = (
            f"After adjusting for background, the share with a favorable view among {spec.treated_phrase} "
            f"differs from {spec.comparison_phrase} by {_signed(PP * primary.estimate)} percentage points "
            f"(95% CI {ci}), which cannot be told apart from zero."
        )
    else:
        headline = (
            f"After adjusting for background, the share with a favorable view is about "
            f"{abs(PP * primary.estimate):.1f} percentage points {direction} among {spec.treated_phrase} than "
            f"among {spec.comparison_phrase} (95% CI {ci}). This is an adjusted association, not proof "
            f"of an effect."
        )
    estimates = [e.estimate for e in analysis.effects if e.family != "naive"]
    return {
        "headline": headline + f" The unadjusted gap was {_signed(PP * naive.estimate)} points, so adjustment moves it "
        f"by {_signed(PP * (primary.estimate - naive.estimate))}.",
        "estimator_agreement": (
            f"Adjusted estimators range from {_signed(PP * min(estimates))} to "
            f"{_signed(PP * max(estimates))} points across regression, IPW and AIPW with two learner "
            f"types; a wide range would signal dependence on the modelling choices."
        ),
        "sensitivity_to_unmeasured_confounding": (
            f"The adjusted risk ratio is {rr:.2f}. An unmeasured factor would need a risk-ratio association of about "
            f"{e_point:.2f} with both the exposure and favorable sentiment to explain it away entirely"
            + (
                "; the interval already includes no effect."
                if e_ci == 1.0
                else f", or {e_ci:.2f} to move the confidence limit nearest zero to no effect."
            )
        ),
        "negative_control": (
            f"The negative-control outcome (being 35 or older, which the exposure cannot change) "
            f"shows an adjusted gap of {_signed(PP * placebo.estimate)} points "
            f"({_signed(PP * placebo.lo)} to {_signed(PP * placebo.hi)}) and "
            f"{_negative_control_reading(primary, placebo)}."
        ),
        "heterogeneity": (
            f"The cross-fitted DR-learner's calibration slope is "
            f"{analysis.calibration_fit['slope']:.2f} (SE {analysis.calibration_fit['slope_se']:.2f}; "
            f"1 would mean well-calibrated heterogeneity, 0 none). Subgroup differences should be "
            f"read as exploratory."
        ),
    }


# =====================================================================================================================
# Figures
# =====================================================================================================================
EFFECT_COLORS = {"naive": viz.GREY, "regression": viz.TEAL, "ipw": viz.ORANGE, "aipw": viz.BLUE}
TREATMENT_COLORS = (viz.BLUE, viz.PURPLE)


def _pp_axis(ax: Axes, label: str = "Difference in probability of favorable sentiment (percentage points)") -> None:
    ax.set_xlabel(label)
    ax.axvline(0, color=viz.INK, lw=1.0, zorder=1)


def _suptitle(fig: Figure, text: str) -> None:
    fig.suptitle(text, x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=viz.INK)


def _overlap_title(analyses: Sequence[Analysis]) -> str:
    worst = max(a.overlap[PRIMARY_LEARNER]["share_outside_band"] for a in analyses)
    verdict = "Overlap is adequate" if worst < THIN_OVERLAP_SHARE else "Overlap is thin"
    return (
        f"{verdict}: at most {worst:.1%} of respondents have a propensity outside {OVERLAP_BAND[0]}-{OVERLAP_BAND[1]}"
    )


def _estimator_title(analyses: Sequence[Analysis]) -> str:
    shifts = [PP * abs(e.estimate - a.naive.estimate) for a in analyses for e in a.effects if e.family != "naive"]
    return (
        f"Adjusting for background moves the naive gaps by at most {max(shifts):.1f} points "
        f"({_signed(PP * analyses[0].naive.estimate)} and {_signed(PP * analyses[1].naive.estimate)})"
    )


def _significant_groups(analyses: Sequence[Analysis], attribute: str) -> str:
    flagged_names = []
    for analysis in analyses:
        table = getattr(analysis, attribute)
        flagged_names += [f"{g}, {analysis.spec.title}" for g in table.loc[table["p_holm"] < ALPHA, "group"]]
    total = sum(len(getattr(a, attribute)) for a in analyses)
    verdict = f"{len(flagged_names)} of {total} subgroups differ from the overall effect after Holm correction"
    return f"{verdict}\nFlagged: {'; '.join(flagged_names)}" if flagged_names else verdict


def _evalue_title(analyses: Sequence[Analysis]) -> str:
    """Two-line title: the confounder strength that nulls each point estimate, and the weaker one for its CI limit."""
    points = " and ".join(f"{e_value(a.primary.risk_ratio):.2f}" for a in analyses)
    bounds = " and ".join(
        f"{e_value_for_ci(a.primary.risk_ratio, a.primary.rr_lo, a.primary.rr_hi):.2f}" for a in analyses
    )
    return (
        f"A hidden confounder with risk ratio {points} (org expectation, heavy use) with both exposure and "
        f"outcome\ncould explain the point estimates away; explaining away the CI limits needs only {bounds}"
    )


def fig_overlap(analyses: Sequence[Analysis]) -> str:
    """Mirrored propensity histograms: the arms overlap where both bars are tall at the same propensity."""
    fig, axes = plt.subplots(1, len(analyses), figsize=(11.5, 4.4), sharey=False)
    bins = np.linspace(0, 1, 41)
    for ax, analysis in zip(axes, analyses, strict=True):
        prop = analysis.nuisances[PRIMARY_LEARNER].propensity
        ax.hist(prop[analysis.arm == 1], bins=bins, color=viz.BLUE, alpha=0.85, label="Treated")
        ax.hist(
            prop[analysis.arm == 0],
            bins=bins,
            color=viz.ORANGE,
            alpha=0.85,
            label="Comparison",
            weights=-np.ones((analysis.arm == 0).sum()),
        )
        ax.axhline(0, color=viz.INK, lw=0.8)
        ax.set_yticks(ax.get_yticks())
        ax.set_yticklabels([f"{abs(int(t)):,}" for t in ax.get_yticks()])
        ax.set_xlim(0, 1)
        auc = analysis.overlap[PRIMARY_LEARNER]["propensity_auc"]
        outside = analysis.overlap[PRIMARY_LEARNER]["share_outside_band"]
        ax.set_title(f"{analysis.spec.title}\nAUC {auc:.2f}; {outside:.1%} outside 0.05-0.95", fontsize=10.5)
        ax.set_xlabel("Cross-fitted propensity of being treated (gradient boosting)")
        ax.set_ylabel("Respondents (count per bin)")
        ax.legend(loc="upper right")
    _suptitle(fig, _overlap_title(analyses))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return viz.save(fig, "fig_cau_01_overlap", subtitle="Mirror histograms: treated above the axis, comparison below")


def fig_love(analysis: Analysis, number: int) -> str:
    """Love plot: worst-level |SMD| per covariate, unweighted versus IPW-weighted, with the 0.1 guide."""
    table = analysis.balance.sort_values("before").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    positions = np.arange(len(table))
    series = (
        ("before", "Unadjusted", viz.GREY, "o"),
        ("after_gbm", "IPW, gradient boosting", viz.BLUE, "D"),
        ("after_logit", "IPW, logistic", viz.ORANGE, "s"),
    )
    for column, label, color, marker in series:
        ax.scatter(table[column], positions, color=color, marker=marker, s=46, label=label, zorder=3)
    ax.axvline(SMD_THRESHOLD, color=viz.RED, ls="--", lw=1.2)
    ax.text(SMD_THRESHOLD, len(table) - 0.35, " 0.10 guide", color=viz.RED, fontsize=9, va="bottom")
    ax.set_yticks(positions)
    ax.set_yticklabels(table["covariate"])
    ax.set_xlabel("Largest absolute standardised mean difference over the covariate's levels")
    ax.set_ylim(-0.7, len(table) + 0.1)
    ax.legend(loc="lower right")
    worst = analysis.balance[["after_gbm", "after_logit"]].to_numpy().max()
    before_worst = analysis.balance["before"].max()
    _suptitle(fig, f"{analysis.spec.title}: weighting cuts the worst imbalance from {before_worst:.2f} to {worst:.2f}")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return viz.save(
        fig,
        f"fig_cau_{number:02d}_love_{analysis.spec.key}",
        subtitle="Covariate balance before and after inverse-probability weighting (cross-fitted propensities)",
    )


def _forest_axis(ax: Axes, effects: Sequence[Effect], title: str) -> None:
    ordered = list(effects)[::-1]
    for row, effect in enumerate(ordered):
        color = EFFECT_COLORS[effect.family]
        if effect.has_interval:
            ax.errorbar(
                PP * effect.estimate,
                row,
                xerr=[[PP * (effect.estimate - effect.lo)], [PP * (effect.hi - effect.estimate)]],
                fmt="o",
                color=color,
                capsize=3,
                ms=6,
            )
        else:
            ax.scatter(PP * effect.estimate, row, facecolors="white", edgecolors=color, s=40, zorder=3)
    ax.set_yticks(range(len(ordered)))
    ax.set_yticklabels([e.label for e in ordered])
    ax.set_title(title, fontsize=10.5)
    _pp_axis(ax, "Difference in P(favorable), percentage points (95% CI)")


def fig_estimators(analyses: Sequence[Analysis]) -> str:
    """Forest plot comparing every estimator for each treatment."""
    fig, axes = plt.subplots(1, len(analyses), figsize=(12.5, 4.8))
    for ax, analysis in zip(axes, analyses, strict=True):
        _forest_axis(ax, analysis.effects, analysis.spec.title)
    axes[1].set_yticklabels([])
    lows = [PP * e.lo for a in analyses for e in a.effects if e.has_interval]
    highs = [PP * e.hi for a in analyses for e in a.effects if e.has_interval]
    for ax in axes:
        ax.set_xlim(min(lows) - 1, max(highs) + 1)
    _suptitle(fig, _estimator_title(analyses))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return viz.save(
        fig,
        "fig_cau_04_estimators",
        subtitle="Influence-function 95% CIs; hollow markers = regression adjustment, "
        "which has no valid plug-in interval",
    )


def fig_evalues(analyses: Sequence[Analysis]) -> str:
    """Confounder-strength curves: an unmeasured confounder above a curve would explain the estimate away."""
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    for analysis, color in zip(analyses, TREATMENT_COLORS, strict=True):
        primary = analysis.primary
        x, y = evalue_curve(primary.risk_ratio)
        ax.plot(x, y, color=color, label=f"{analysis.spec.title}: estimate (RR {primary.risk_ratio:.2f})")
        point = e_value(primary.risk_ratio)
        ax.scatter([point], [point], color=color, s=60, zorder=4)
        ax.annotate(
            f"E = {point:.2f}", (point, point), textcoords="offset points", xytext=(8, 6), color=color, fontsize=9.5
        )
        bound = e_value_for_ci(primary.risk_ratio, primary.rr_lo, primary.rr_hi)
        nearest = primary.rr_lo if primary.risk_ratio > 1 else primary.rr_hi
        if bound > 1:
            bx, by = evalue_curve(nearest)
            ax.plot(bx, by, color=color, ls="--", label=f"{analysis.spec.title}: CI limit (E = {bound:.2f})")
        else:
            ax.text(
                0.98,
                0.04 + 0.05 * analyses.index(analysis),
                f"{analysis.spec.title}: CI includes RR = 1 (E = 1)",
                transform=ax.transAxes,
                ha="right",
                color=color,
                fontsize=9,
            )
    ax.set_xlim(1, 4)
    ax.set_ylim(1, 4)
    ax.set_xlabel("Confounder-treatment association (risk ratio)")
    ax.set_ylabel("Confounder-outcome association (risk ratio)")
    ax.legend(loc="upper right")
    _suptitle(fig, _evalue_title(analyses))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return viz.save(
        fig,
        "fig_cau_05_evalues",
        subtitle="E-values: strength a hidden confounder needs with both exposure and outcome (above a curve = enough)",
    )


def _group_panel(ax: Axes, table: pd.DataFrame, overall: Effect, horizontal: bool, title: str) -> None:
    """Subgroup effects with CIs against the overall AIPW estimate (shaded band)."""
    labels = [
        f"{g} (n={n:,})" if horizontal else f"{g}\n(n={n:,})" for g, n in zip(table["group"], table["n"], strict=False)
    ]
    positions = np.arange(len(table))
    band = (PP * overall.lo, PP * overall.hi)
    if horizontal:
        ax.axvspan(*band, color=viz.BLUE, alpha=0.12, label="Overall effect, 95% CI")
        ax.errorbar(
            table["ate_pp"],
            positions,
            xerr=[table["ate_pp"] - table["lo_pp"], table["hi_pp"] - table["ate_pp"]],
            fmt="o",
            color=viz.BLUE,
            capsize=3,
        )
        ax.set_yticks(positions)
        ax.set_yticklabels(labels)
        ax.set_ylim(-0.6, len(table) - 0.4)
        _pp_axis(ax, "Difference in P(favorable), pp (95% CI)")
    else:
        ax.axhspan(*band, color=viz.BLUE, alpha=0.12, label="Overall effect, 95% CI")
        ax.errorbar(
            positions,
            table["ate_pp"],
            yerr=[table["ate_pp"] - table["lo_pp"], table["hi_pp"] - table["ate_pp"]],
            fmt="o",
            color=viz.BLUE,
            capsize=3,
        )
        ax.axhline(0, color=viz.INK, lw=1.0, zorder=1)
        ax.set_xticks(positions)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Difference in P(favorable), percentage points")
        ax.set_xlabel("Years of professional experience")
    ax.set_title(title, fontsize=10.5)


def fig_cate_experience(analyses: Sequence[Analysis]) -> str:
    fig, axes = plt.subplots(1, len(analyses), figsize=(12.5, 4.6), sharey=False)
    for ax, analysis in zip(axes, analyses, strict=True):
        _group_panel(ax, analysis.experience, analysis.primary, False, analysis.spec.title)
    axes[0].legend(loc="best")
    _suptitle(fig, f"By experience band: {_significant_groups(analyses, 'experience')}")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return viz.save(
        fig,
        "fig_cau_06_cate_experience",
        subtitle="Doubly robust subgroup effects with 95% CIs; shaded band = overall AIPW estimate",
    )


def fig_cate_role(analyses: Sequence[Analysis]) -> str:
    fig, axes = plt.subplots(1, len(analyses), figsize=(13.5, 6.0))
    for ax, analysis in zip(axes, analyses, strict=True):
        table = analysis.roles.sort_values("ate_pp").reset_index(drop=True)
        _group_panel(ax, table, analysis.primary, True, analysis.spec.title)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12))
    _suptitle(fig, f"By role: {_significant_groups(analyses, 'roles')}")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return viz.save(
        fig,
        "fig_cau_07_cate_role",
        subtitle=f"Roles with at least {MIN_GROUP_N} respondents; doubly robust effects with 95% CIs",
    )


def fig_negative_control(analyses: Sequence[Analysis]) -> str:
    """Main estimate against the age placebo outcome and the permuted-exposure placebo, on one scale."""
    fig, axes = plt.subplots(1, len(analyses), figsize=(12.5, 3.9))
    for ax, analysis in zip(axes, analyses, strict=True):
        entries = [("Main: favorable sentiment (AIPW, gbm)", analysis.primary, viz.BLUE)]
        entries += [
            (e.label.replace("Negative-control outcome: ", "Placebo outcome: "), e, viz.ORANGE) for e in analysis.nco
        ]
        for row, (_label, effect, color) in enumerate(entries[::-1]):
            ax.errorbar(
                PP * effect.estimate,
                row,
                xerr=[[PP * (effect.estimate - effect.lo)], [PP * (effect.hi - effect.estimate)]],
                fmt="o",
                color=color,
                capsize=3,
                ms=6,
            )
        placebo = analysis.placebo
        ax.errorbar(
            placebo["mean_estimate_pp"],
            len(entries),
            xerr=[[Z_CRIT * placebo["sd_estimate_pp"]]] * 2,
            fmt="s",
            color=viz.GREY,
            capsize=3,
            ms=6,
        )
        ax.set_yticks(range(len(entries) + 1))
        ax.set_yticklabels([e[0] for e in entries[::-1]] + ["Permuted exposure\n(mean, +/-1.96 SD of draws)"])
        ax.set_title(analysis.spec.title, fontsize=10.5)
        _pp_axis(ax, "Difference in probability (percentage points, 95% CI)")
    axes[1].set_yticklabels([])
    permuted = " and ".join(_signed(a.placebo["mean_estimate_pp"]) for a in analyses)
    _suptitle(
        fig,
        f"Age placebo gaps are {_signed(PP * pick(analyses[0].nco, 'nco').estimate)} and "
        f"{_signed(PP * pick(analyses[1].nco, 'nco').estimate)} points; "
        f"permuting the exposure gives {permuted} points",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return viz.save(
        fig,
        "fig_cau_08_negative_control",
        subtitle="Age (35+) is a negative-control outcome; labels are permuted for the placebo exposure",
    )


def fig_trimming(analyses: Sequence[Analysis]) -> str:
    fig, axes = plt.subplots(1, len(analyses), figsize=(12.0, 4.4))
    for ax, analysis, color in zip(axes, analyses, TREATMENT_COLORS, strict=True):
        table = analysis.trimming
        thresholds = [f"{t:.2f}" for t in table["threshold"]]
        ax.fill_between(range(len(table)), table["lo_pp"], table["hi_pp"], color=color, alpha=0.18)
        ax.plot(range(len(table)), table["ate_pp"], "o-", color=color)
        ticks = [f"{t}\n({share:.0%} kept)" for t, share in zip(thresholds, table["share_kept"], strict=True)]
        low, high = ax.get_ylim()
        if low < 0 < high:  # draw the zero line only when the data already reach it, so it cannot crush the scale
            ax.axhline(0, color=viz.INK, lw=1.0)
        ax.set_xticks(range(len(table)))
        ax.set_xticklabels(ticks)
        ax.set_xlabel("Propensity trimming threshold t (drop rows with propensity < t or > 1 - t)")
        ax.set_ylabel("AIPW difference in P(favorable), percentage points")
        ax.set_title(analysis.spec.title, fontsize=10.5)
    spread = max(float(a.trimming["ate_pp"].max() - a.trimming["ate_pp"].min()) for a in analyses)
    _suptitle(fig, f"Trimming extreme propensities moves the estimates by at most {spread:.1f} points")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return viz.save(fig, "fig_cau_09_trimming", subtitle="Trimming sensitivity (shaded = 95% CI; nuisances held fixed)")


def fig_summary(analyses: Sequence[Analysis]) -> str:
    """Naive versus adjusted effect for each treatment, annotated with the risk ratio and its E-value."""
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    for row, analysis in enumerate(analyses[::-1]):
        naive, primary = analysis.naive, analysis.primary
        ax.plot([PP * naive.estimate, PP * primary.estimate], [row, row], color=viz.GREY, lw=2.5, zorder=1)
        ax.scatter(PP * naive.estimate, row, color=viz.GREY, s=70, zorder=3, label="Naive" if row == 0 else None)
        ax.errorbar(
            PP * primary.estimate,
            row,
            xerr=[[PP * (primary.estimate - primary.lo)], [PP * (primary.hi - primary.estimate)]],
            fmt="o",
            color=viz.BLUE,
            capsize=4,
            ms=8,
            zorder=4,
            label="Adjusted (AIPW, 95% CI)" if row == 0 else None,
        )
    ax.set_yticks(range(len(analyses)))
    ax.set_yticklabels(
        [
            f"{a.spec.title}\nRR {a.primary.risk_ratio:.2f}, E-value {e_value(a.primary.risk_ratio):.2f}"
            for a in analyses[::-1]
        ]
    )
    ax.set_ylim(-0.6, len(analyses) - 0.4)
    _pp_axis(ax, "Difference in probability of favorable sentiment (percentage points)")
    ax.legend(loc="lower right")
    _suptitle(
        fig,
        f"Adjusted gaps: org expectation {_signed(PP * analyses[0].primary.estimate)} points, "
        f"heavy daily use {_signed(PP * analyses[1].primary.estimate)} points",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return viz.save(
        fig, "fig_cau_10_summary", subtitle="Adjusted associations, not proven effects: observational survey data"
    )


def fig_cate_calibration(analyses: Sequence[Analysis]) -> str:
    fig, axes = plt.subplots(1, len(analyses), figsize=(11.5, 4.6))
    for ax, analysis in zip(axes, analyses, strict=True):
        table, fit = analysis.calibration, analysis.calibration_fit
        lim = [
            min(table["predicted_pp"].min(), (table["observed_pp"] - Z_CRIT * table["se_pp"]).min()) - 1,
            max(table["predicted_pp"].max(), (table["observed_pp"] + Z_CRIT * table["se_pp"]).max()) + 1,
        ]
        ax.plot(lim, lim, color=viz.GREY, ls="--", label="Perfect calibration")
        ax.errorbar(
            table["predicted_pp"],
            table["observed_pp"],
            yerr=Z_CRIT * table["se_pp"],
            fmt="o",
            color=viz.BLUE,
            capsize=3,
            label="Quintile of predicted effect (95% CI)",
        )
        ax.set_xlabel("Mean predicted effect in quintile (percentage points)")
        ax.set_ylabel("Observed doubly robust effect (percentage points)")
        ax.set_title(
            f"{analysis.spec.title}\nslope {fit['slope']:.2f} (SE {fit['slope_se']:.2f}), p = {fit['slope_p']:.2f}",
            fontsize=10.5,
        )
        ax.legend(loc="upper left")
    slopes = " and ".join(f"{a.calibration_fit['slope']:.2f}" for a in analyses)
    reliable = any(a.calibration_fit["slope_p"] < ALPHA for a in analyses)
    verdict = "some evidence of heterogeneity" if reliable else "no statistically reliable heterogeneity"
    _suptitle(fig, f"DR-learner calibration slopes of {slopes} (ideal 1): {verdict} at the {ALPHA:.0%} level")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return viz.save(
        fig,
        "fig_cau_11_cate_calibration",
        subtitle="Cross-fitted DR-learner; points near the dashed line and slope near 1 mean real heterogeneity",
    )


def make_figures(analyses: Sequence[Analysis]) -> list[str]:
    """Render every figure and return the file stems (without folder or extension)."""
    paths = [
        fig_overlap(analyses),
        fig_love(analyses[0], 2),
        fig_love(analyses[1], 3),
        fig_estimators(analyses),
        fig_evalues(analyses),
        fig_cate_experience(analyses),
        fig_cate_role(analyses),
        fig_negative_control(analyses),
        fig_trimming(analyses),
        fig_summary(analyses),
        fig_cate_calibration(analyses),
    ]
    return [path.rsplit("/", 1)[-1].removesuffix(".png") for path in paths]


# =====================================================================================================================
# Artifact
# =====================================================================================================================
CAVEATS = [
    (
        "Observational survey data: every number is an adjusted association. No randomisation or natural experiment "
        "identifies a causal effect, so the results must not be read as the effect of a policy or of AI use."
    ),
    (
        "Reverse causation for heavy use (T2): people who already like AI plausibly use it more hours per day. "
        "Sentiment "
        "and usage are recorded in the same survey, so the direction of the arrow cannot be established."
    ),
    (
        "Unmeasured confounding: personality, tech enthusiasm, task type, employer quality and team culture are not in "
        "the data. Attitudes and job satisfaction were excluded on purpose (possible post-treatment variables), so "
        "dispositions that predict both exposure and sentiment cannot be adjusted away. E-values bound this, not "
        "remove it."
    ),
    (
        "T1 treatment is self-reported perception of the employer's AI policy, not the policy itself, and answers from "
        "colleagues in one organisation are clustered but organisation identifiers are absent, so intervals are too "
        "narrow."
    ),
    (
        "T1 contrast is a choice: the comparison group mixes 'optional' (61% favorable) and 'approved tools' (70% "
        "favorable) workplaces; teams that encourage use, 'not sure' and 'no AI use' answers are excluded, so "
        "results do "
        "not apply to them."
    ),
    (
        "T2 splits a graded exposure at 2 hours per day; the lighter group includes non-users and people who answered "
        "'<1 hour', so the contrast blends several dose steps."
    ),
    (
        "Selection: only AI-branch respondents who answered the sentiment question (and only the training split) are "
        "analysed; the survey is a self-selected convenience sample, so estimates do not generalise to all developers."
    ),
    (
        "Positivity and overlap are checked with propensities and trimming but only on measured covariates; coarse "
        "variables (collapsed country, 'Other' role, bucketed age and organisation size) leave residual confounding."
    ),
    (
        "SUTVA is doubtful: colleagues' AI use and organisational mandates interact, so one respondent's treatment can "
        "affect another's sentiment."
    ),
    (
        "Regression-adjustment estimates carry no interval because its plug-in influence function ignores "
        "outcome-model "
        "estimation error; read the AIPW intervals. Nuisance fits use a single cross-fitting partition."
    ),
    (
        "Heterogeneity results are exploratory: subgroup tests are Holm-corrected within each treatment and dimension, "
        "but the DR-learner calibration slope is the better guide to whether any real subgroup structure exists."
    ),
    (
        "The negative-control outcome (age) is a weak placebo because experience and role proxy age; a null result "
        "there "
        "does not certify the adjustment set. The permuted-exposure check audits only the estimation code."
    ),
]


def effect_rows(effects: Sequence[Effect]) -> list[dict]:
    return [e.as_pp() for e in effects]


def table_rows(table: pd.DataFrame) -> list[dict]:
    return json.loads(table.round(4).to_json(orient="records"))


def analysis_artifact(analysis: Analysis) -> dict:
    """JSON-ready summary of one treatment: estimates, diagnostics, sensitivity, heterogeneity and wording."""
    primary = analysis.primary
    return {
        "title": analysis.spec.title,
        "contrast": analysis.spec.contrast,
        "sample": analysis.sample,
        "primary_estimator": "AIPW (cross-fitted, gradient boosting)",
        "effects": effect_rows(analysis.effects),
        "overlap": analysis.overlap,
        "balance_max_abs_smd": table_rows(analysis.balance),
        "trimming": table_rows(analysis.trimming),
        "e_value": {
            "risk_ratio": round(primary.risk_ratio, 3),
            "estimate": round(e_value(primary.risk_ratio), 3),
            "ci_limit": round(e_value_for_ci(primary.risk_ratio, primary.rr_lo, primary.rr_hi), 3),
        },
        "heterogeneity": {
            "by_experience": table_rows(analysis.experience),
            "by_role": table_rows(analysis.roles),
            "calibration_quintiles": table_rows(analysis.calibration),
            "calibration_fit": {k: round(v, 4) for k, v in analysis.calibration_fit.items()},
        },
        "negative_control": {"outcome_age_35_plus": effect_rows(analysis.nco), "permuted_exposure": analysis.placebo},
        "interpretation": interpret(analysis),
    }


def run() -> dict:
    """Run both treatment analyses, write figures and ``artifacts/causal.json``, return the headline numbers."""
    with threadpool_limits(limits=MAX_WORKERS):
        train = P.load_train()
        analyses = [analyse(spec, train) for spec in TREATMENTS]
    figures = make_figures(analyses)
    artifact = {
        "question": "Is AI-use context (organisational expectation, heavy daily use) associated with favorable "
        "sentiment after adjusting for pre-treatment context? Adjusted associations only.",
        "confounders": CONFOUNDERS,
        "treatments": {a.spec.key: analysis_artifact(a) for a in analyses},
        "figures": figures,
        "caveats": CAVEATS,
    }
    C.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (C.ARTIFACTS / "causal.json").write_text(json.dumps(artifact, indent=2))
    return {
        a.spec.key: {
            "naive_pp": round(PP * a.naive.estimate, 2),
            "aipw_pp": round(PP * a.primary.estimate, 2),
            "ci_pp": [round(PP * a.primary.lo, 2), round(PP * a.primary.hi, 2)],
            "e_value": round(e_value(a.primary.risk_ratio), 2),
        }
        for a in analyses
    }


if __name__ == "__main__":
    print(run())
