"""Developer archetypes: are there distinct ways of using and judging AI, and do they differ in sentiment?

Method
------
Respondents are clustered on three feature families (AI usage, organisational policy, attitudes) and
*never* on sentiment, so sentiment is a genuinely external validation of the segments. Context variables (age,
role, experience) are held back for profiling only.

1. ``linear_preprocessor`` one-hot encodes and scales the clustering features. A truncated SVD of that matrix is an
   MCA-like embedding: it turns sparse one-hot data, where Euclidean distance is dominated by the number of
   categories, into a few dense axes. The number of components is the smallest that explains a target share of the
   variance, within fixed bounds.
2. K-means, a diagonal Gaussian mixture and Ward agglomerative clustering are compared for k = 2..9 using the
   silhouette, the Davies-Bouldin index, the mixture's BIC and bootstrap stability (adjusted Rand index between
   models fitted on independent bootstrap resamples).
3. k is chosen by an explicit rule (:func:`select_k`): only splits that are stable, have no tiny segment and are
   fine-grained enough to be called archetypes are eligible, and the best silhouette among them wins.
4. Segments are profiled by feature prevalence and lift, named programmatically from their most distinctive
   features, and validated against sentiment with Wilson intervals and a Holm-adjusted test per segment.

Assumptions and limits
----------------------
* The data are the respondents who answered the sentiment question, so segments describe *those who answered*.
* The embedding is fitted once on all training rows; the bootstrap measures the stability of the clustering step,
  not of the embedding. Descriptive work only: no held-out rows are touched.
* Several clustering features (trust, reasons for avoiding AI) are conceptually close to sentiment, so the sentiment
  validation is informative but not independent of the segment definitions.
* Item non-response is itself structure: respondents who stopped answering form their own segment, which is
  reported rather than hidden.
"""

from __future__ import annotations

import json
import textwrap
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from scipy import stats
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.metrics.cluster import contingency_matrix
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from . import config as C
from . import evaluate as E
from . import features as F
from . import pipeline as P
from . import viz

# ---------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------
CLUSTER_FAMILIES = ("usage", "org_policy", "attitudes")  # "context" is reserved for profiling
MAX_THREADS = 2

EXPLAINED_VARIANCE_TARGET = 0.60  # share of variance the embedding must keep
MIN_COMPONENTS, MAX_COMPONENTS = 5, 30

K_VALUES = tuple(range(2, 10))
SILHOUETTE_SAMPLE = 4000  # silhouette is O(n^2); a fixed random subsample keeps it cheap and comparable
KMEANS_N_INIT = 5
GMM_N_INIT = 2
WARD_MAX_ROWS = 4000  # the Ward linkage matrix is O(n^2) in memory; rows beyond this join by nearest centroid
N_STABILITY_PAIRS = 12
STABILITY_SAMPLE = 4000
N_SEGMENT_BOOTSTRAPS = 30

# k-selection rule (see select_k)
STABILITY_FLOOR = 0.80  # mean ARI between independent bootstrap fits
MIN_SEGMENT_SHARE = 0.05  # a segment under 5% of respondents is too small to profile or act on
MIN_SEGMENTS = 4  # two or three groups cannot express "archetypes"; see select_k
SILHOUETTE_TOLERANCE = 0.01  # silhouettes this close are treated as a tie; the simpler (smaller) k wins
# Rough reading of the silhouette (Kaufman & Rousseeuw, 1990)
SILHOUETTE_STRONG, SILHOUETTE_WEAK = 0.50, 0.25
# Cluster-wise Jaccard stability thresholds (Hennig, 2007)
JACCARD_STABLE, JACCARD_PATTERN = 0.75, 0.60

# Profiling and naming
MIN_INDICATOR_PREVALENCE = 0.05  # indicators rarer than this are not shown in the heatmap
MIN_NAME_LIFT = 1.25
MIN_NAME_DIFF = 0.05  # a naming feature must be at least 5 points more common in the segment than overall
NAME_TERMS, MAX_NAME_TERMS = 2, 4
HEATMAP_ROWS = 24
MIN_PLOTTED_LIFT = 0.1  # guards log(0) for answers a segment never gives; far below the colour-scale floor
TOP_FEATURES_REPORTED = 5
N_ROLE_CATEGORIES = 6

# Maps and inference
TSNE_SAMPLE = 4000
TSNE_PERPLEXITY = 40
HEX_GRIDSIZE, HEX_MIN_COUNT = 24, 8
N_BOOTSTRAP_V = 300
V_SMALL, V_MEDIUM, V_LARGE = 0.1, 0.3, 0.5  # Cohen's w benchmarks; divided by sqrt(df*) for Cramer's V
ASSOCIATION_CMAP = LinearSegmentedColormap.from_list("white_blue", ["#f4f5f7", viz.BLUE])
Z_95 = 1.96

SEGMENT_COLORS = [*viz.CYCLE, "#8a6d3b", "#d36ba8"]
ALGORITHM_COLORS = {"KMeans": viz.BLUE, "Gaussian mixture": viz.ORANGE, "Ward": viz.GREEN}
AGE_LABELS = {1: "<18", 2: "18-24", 3: "25-34", 4: "35-44", 5: "45-54", 6: "55-64", 7: "65+"}
DIVERGING = LinearSegmentedColormap.from_list("orange_blue", [viz.ORANGE, "#f4f5f7", viz.BLUE])
GROUP_COLUMNS = ("Group", "Indicator")

Predictor = Callable[[np.ndarray], np.ndarray]


# ---------------------------------------------------------------------------------------------
# Human-readable names for the survey answers (used for profiling and naming only)
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class QuestionSpec:
    """A single-choice question: heading shown in figures, wording of its "skipped" flag, short level labels."""

    group: str
    skipped: str
    levels: Mapping[str, str]


QUESTIONS: dict[str, QuestionSpec] = {
    "AIUse": QuestionSpec(
        "Org policy",
        "org-policy",
        {
            "AI use is mostly optional and left up to individuals": "AI use optional",
            "My organization provides approved AI tools and guidance for how to use them": "approved tools + guidance",
            "Some teams actively encourage AI use, but practices vary across the organization": (
                "encouraged by some teams"
            ),
            "My organization expects some employees to use AI tools for certain types of work": "AI use expected",
            "My organization measures or evaluates AI use as part of employee or team performance": "AI use measured",
            "My organization does not currently use AI tools or agents for work": "org does not use AI",
            "Not sure": "policy unknown",
        },
    ),
    "AITry": QuestionSpec(
        "Org tooling",
        "org-tooling",
        {
            "We use a few approved tools or models": "few approved tools",
            "We mostly use one approved tool or model": "one approved tool",
            "Different teams choose their own tools or models": "teams pick own tools",
            "We are trying multiple tools or models before deciding what to use longer-term": "trialling many tools",
            "We are building internal tools or models": "building in-house tools",
            "We are not using AI tools or models in a meaningful way": "no real org AI use",
            "Not sure": "tooling unknown",
        },
    ),
    "AITrust": QuestionSpec(
        "Trust",
        "trust",
        {
            "I trust it when I can easily verify the output": "trusts if verifiable",
            "I trust it for many tasks, but not important work decisions": "trusts except big decisions",
            "I trust it for low-risk work tasks only": "trusts low-risk only",
            "I do not trust it for most work tasks": "distrusts for most work",
            "I trust it for many tasks, including important work decisions": "trusts even big decisions",
            "Not sure / I do not use AI tools": "unsure / non-user",
        },
    ),
    "AIAvoid": QuestionSpec(
        "Avoids AI because",
        "avoidance",
        {
            "I do not avoid using AI at work or school": "does not avoid AI",
            "Concern over losing job skills or training an AI to replace you": "fears skill loss / replacement",
            "Issues with privacy or security": "privacy or security",
            "Moral or ethical concerns": "ethical concerns",
            "Environmental concerns": "environmental concerns",
            "Difficulty or lack of training": "lacks training",
            "Other, please specify:": "other reason",
        },
    ),
    "AIToolSwitch": QuestionSpec(
        "Tool switching",
        "tool-switching",
        {
            "No": "has not switched tools",
            "Yes — better output quality": "switched for quality",
            "Yes — my organization required or recommended a different tool": "switched at org request",
            "Yes — better integration with my workflow or development environment": "switched for integration",
            "Yes — lower cost": "switched for cost",
            "Yes — better support for agents, automation, or coding workflows": "switched for agent support",
            "Yes — the previous tool became too expensive, limited, or unavailable": "switched, tool unavailable",
            "Yes — another reason (write in)": "switched, other reason",
            "Other": "other switching reason",
        },
    ),
}


@dataclass(frozen=True)
class BlockSpec:
    """A multi-select question stored as ``<column>__<atom>`` 0/1 columns (NaN when the question was skipped)."""

    group: str
    skipped: str
    atoms: Mapping[str, str]


BLOCKS: dict[str, BlockSpec] = {
    "AISelect": BlockSpec(
        "Tools used",
        "tools-used",
        {
            "ai_agents_or_automated_workflows": "uses AI agents",
            "ai_coding_assistants_or_coding_agents": "uses coding assistants",
            "general_purpose_ai_chat_tools": "uses general chat tools",
            "i_don_t_use_ai_tools": "uses no AI tools",
            "internal_ai_tools_built_by_my_company": "uses in-house AI tools",
        },
    ),
    "Disruption": BlockSpec(
        "AI problems hit",
        "problems",
        {
            "hallucinated_package_config": "hallucinated packages/config",
            "hard_to_review_generated_code": "hard-to-review code",
            "incorrect_or_stale_internal_knowledge": "stale internal knowledge",
            "licensing_source_uncertainty": "licensing uncertainty",
            "missing_context": "missing context",
            "other_please_specify": "other problems",
            "outdated_apis": "outdated APIs",
            "plausible_but_wrong_code": "plausible-but-wrong code",
            "poor_debugging_path": "poor debugging path",
            "security_privacy_issue": "security/privacy issues",
        },
    ),
    "AIWorkNext": BlockSpec(
        "After AI output",
        "after-output",
        {
            "ask_a_coworker": "asks a coworker",
            "compare_against_codebase_context": "checks against codebase",
            "i_do_not_use_ai_tools": "no AI step",
            "inspect_tests_security_implications": "inspects tests/security",
            "read_official_docs": "reads official docs",
            "run_it_locally": "runs it locally",
            "search_stack_overflow": "searches Stack Overflow",
            "use_as_is": "uses output as-is",
        },
    ),
}

DAILY_FREQUENCY = 3  # AIFreq_k == 3 means "Daily"; k = 1..4 aligns with the four tool types below
DAILY_TOOL_LABELS = {1: "daily coding assistant", 2: "daily chat tool", 3: "daily AI agent", 4: "daily in-house tool"}
HEAVY_DAILY_LEVEL = 4  # ai_daily >= 4 is "2-4 hours/day" or more
LIGHT_DAILY_LEVEL = 1  # ai_daily <= 1 is under an hour a day
HIGH_RATING, LOW_RATING = 4, 2  # 1-5 ordinal answers: >=4 favourable reading, <=2 unfavourable reading

ORDINAL_RULES: list[tuple[str, str, str, Callable[[pd.Series], pd.Series]]] = [
    ("ai_daily", "Usage intensity", "2+ hours/day with AI", lambda s: s >= HEAVY_DAILY_LEVEL),
    ("ai_daily", "Usage intensity", "under 1 hour/day with AI", lambda s: s <= LIGHT_DAILY_LEVEL),
    *[(f"ai_freq_{k}", "Tools used", label, lambda s: s == DAILY_FREQUENCY) for k, label in DAILY_TOOL_LABELS.items()],
    ("ai_complex", "Judgement", "AI good on complex tasks", lambda s: s >= HIGH_RATING),
    ("ai_complex", "Judgement", "AI poor on complex tasks", lambda s: s <= LOW_RATING),
    ("knowledge_source_ai", "Judgement", "AI a key knowledge source", lambda s: s >= HIGH_RATING),
    ("knowledge_source_ai", "Judgement", "AI a minor knowledge source", lambda s: s <= LOW_RATING),
]
SKIPPED_ORDINALS = [("ai_daily", "daily-hours"), ("knowledge_source_ai", "knowledge-source")]
NON_RESPONSE_GROUP = "Non-response"


# ---------------------------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Embedding:
    """SVD scores and the explained-variance profile that justified their dimensionality."""

    scores: np.ndarray
    explained: np.ndarray  # variance ratio of every computed component, for the scree plot
    n_components: int
    n_encoded_features: int


def choose_n_components(
    explained: np.ndarray,
    target: float = EXPLAINED_VARIANCE_TARGET,
    lo: int = MIN_COMPONENTS,
    hi: int = MAX_COMPONENTS,
) -> int:
    """Smallest number of components whose cumulative variance reaches ``target``, clipped to [lo, hi].

    Variance in one-hot data is spread thinly over many axes, so a classical 90% rule would keep most of the
    noise. A fixed target with explicit bounds is easy to defend and to audit on the scree plot.
    """
    cumulative = np.cumsum(explained)
    reached = int(np.searchsorted(cumulative, target) + 1)
    return int(np.clip(reached, lo, min(hi, len(explained))))


def embed(df: pd.DataFrame, columns: list[str], seed: int = C.SEED) -> Embedding:
    """One-hot + scale the clustering features, then reduce with a truncated SVD.

    ``arpack`` is deterministic and returns nested components, so the first ``n`` columns of one decomposition
    are the ``n``-component embedding. The SVD is uncentred (as is standard for one-hot indicators); the first
    axis therefore partly encodes overall answer density, which is what a non-response segment looks like.
    """
    encoded = F.linear_preprocessor(df, columns).fit_transform(df[columns]).to_numpy()
    n_max = min(MAX_COMPONENTS, encoded.shape[1] - 1)
    svd = TruncatedSVD(n_components=n_max, algorithm="arpack", random_state=seed).fit(encoded)
    n_keep = choose_n_components(svd.explained_variance_ratio_)
    scores = svd.transform(encoded)[:, :n_keep]
    return Embedding(scores, svd.explained_variance_ratio_, n_keep, encoded.shape[1])


# ---------------------------------------------------------------------------------------------
# Clustering algorithms behind one interface
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FittedPartition:
    """A fitted clustering that can label new rows. ``bic`` is only defined for probabilistic models."""

    predict: Predictor
    bic: float | None = None


Fitter = Callable[[np.ndarray, Sequence[int], int], dict[int, FittedPartition]]


def _nearest_centroid(centroids: np.ndarray) -> Predictor:
    """Assign rows to the closest centroid: the out-of-sample rule for a hierarchical (Ward) partition."""
    return lambda X: cdist(X, centroids).argmin(axis=1)


def fit_kmeans(X: np.ndarray, ks: Sequence[int], seed: int) -> dict[int, FittedPartition]:
    """K-means for each k: the baseline, favouring compact, similarly sized, spherical groups."""
    return {k: FittedPartition(KMeans(k, n_init=KMEANS_N_INIT, random_state=seed).fit(X).predict) for k in ks}


def fit_gmm(X: np.ndarray, ks: Sequence[int], seed: int) -> dict[int, FittedPartition]:
    """Gaussian mixture with diagonal covariances.

    SVD scores are uncorrelated by construction, so a diagonal covariance keeps the flexibility of unequal
    spreads per axis without the parameter explosion (and BIC distortion) of full covariances.
    """
    fitted = {}
    for k in ks:
        model = GaussianMixture(k, covariance_type="diag", n_init=GMM_N_INIT, random_state=seed).fit(X)
        fitted[k] = FittedPartition(model.predict, float(model.bic(X)))
    return fitted


def fit_ward(X: np.ndarray, ks: Sequence[int], seed: int) -> dict[int, FittedPartition]:
    """Ward agglomerative clustering: one linkage tree, cut at every k.

    The tree is built on at most ``WARD_MAX_ROWS`` randomly chosen rows; every other row joins the nearest
    cluster centroid, which gives Ward the same out-of-sample interface as the other two algorithms.
    """
    sample = X
    if len(X) > WARD_MAX_ROWS:
        sample = X[np.random.default_rng(seed).choice(len(X), WARD_MAX_ROWS, replace=False)]
    tree = linkage(sample, method="ward")
    fitted = {}
    for k in ks:
        labels = cut_tree(tree, n_clusters=k).ravel()
        centroids = np.vstack([sample[labels == c].mean(axis=0) for c in range(k)])
        fitted[k] = FittedPartition(_nearest_centroid(centroids))
    return fitted


FITTERS: dict[str, Fitter] = {"KMeans": fit_kmeans, "Gaussian mixture": fit_gmm, "Ward": fit_ward}


# ---------------------------------------------------------------------------------------------
# Stability
# ---------------------------------------------------------------------------------------------
def stability_by_k(
    fit: Fitter,
    X: np.ndarray,
    ks: Sequence[int],
    *,
    n_pairs: int = N_STABILITY_PAIRS,
    sample_size: int = STABILITY_SAMPLE,
    seed: int = C.SEED,
) -> dict[int, np.ndarray]:
    """Adjusted Rand index between pairs of models fitted on independent bootstrap resamples.

    Both models label the *same* rows (all of ``X``), so the ARI measures how much the partition depends on which
    respondents happened to be drawn. 1 means the same grouping every time, ~0 means no agreement beyond chance.
    A high value says the structure is reproducible; it does not say the structure is meaningful.
    """
    rng = np.random.default_rng(seed)
    size = min(sample_size, len(X))
    scores: dict[int, list[float]] = {k: [] for k in ks}
    for _ in range(n_pairs):
        labelled = []
        for _ in range(2):
            resample = X[rng.integers(0, len(X), size)]
            fitted = fit(resample, ks, int(rng.integers(2**31 - 1)))
            labelled.append({k: fitted[k].predict(X) for k in ks})
        for k in ks:
            scores[k].append(adjusted_rand_score(labelled[0][k], labelled[1][k]))
    return {k: np.asarray(v) for k, v in scores.items()}


def best_match_jaccard(reference: np.ndarray, other: np.ndarray) -> np.ndarray:
    """For each reference cluster, its Jaccard overlap with the best-matching cluster of another partition.

    Cluster-wise Jaccard (Hennig, 2007) answers "does *this* segment reappear?" and is invariant to label
    numbering. Reference labels must be ``0..k-1``.
    """
    overlap = contingency_matrix(reference, other).astype(float)
    union = overlap.sum(axis=1, keepdims=True) + overlap.sum(axis=0, keepdims=True) - overlap
    return (overlap / union).max(axis=1)


def segment_jaccards(
    fit: Fitter,
    X: np.ndarray,
    k: int,
    reference: np.ndarray,
    *,
    n_boot: int = N_SEGMENT_BOOTSTRAPS,
    sample_size: int = STABILITY_SAMPLE,
    seed: int = C.SEED,
) -> np.ndarray:
    """``(n_boot, k)`` matrix of per-segment Jaccard recovery from bootstrap refits, rows labelled by ``reference``."""
    rng = np.random.default_rng(seed)
    size = min(sample_size, len(X))
    rows = []
    for _ in range(n_boot):
        resample = X[rng.integers(0, len(X), size)]
        refit = fit(resample, [k], int(rng.integers(2**31 - 1)))[k]
        rows.append(best_match_jaccard(reference, refit.predict(X)))
    return np.vstack(rows)


# ---------------------------------------------------------------------------------------------
# Comparison grid and the k-selection rule
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class GridResult:
    """Metrics for every (algorithm, k) plus the fitted partitions, so nothing is fitted twice."""

    table: pd.DataFrame
    fitted: dict[str, dict[int, FittedPartition]]


def _silhouette(X: np.ndarray, labels: np.ndarray, seed: int) -> float:
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(silhouette_score(X, labels, sample_size=SILHOUETTE_SAMPLE, random_state=seed))


def evaluate_grid(
    X: np.ndarray,
    fitters: Mapping[str, Fitter] = FITTERS,
    ks: Sequence[int] = K_VALUES,
    *,
    n_pairs: int = N_STABILITY_PAIRS,
    seed: int = C.SEED,
) -> GridResult:
    """Fit every algorithm at every k and score it with internal validity and bootstrap stability."""
    rows, fitted_all = [], {}
    for name, fit in fitters.items():
        fitted = fit(X, ks, seed)
        stability = stability_by_k(fit, X, ks, n_pairs=n_pairs, seed=seed)
        fitted_all[name] = fitted
        for k in ks:
            labels = fitted[k].predict(X)
            sizes = np.bincount(labels, minlength=k)
            rows.append(
                {
                    "algorithm": name,
                    "k": k,
                    "silhouette": _silhouette(X, labels, seed),
                    "davies_bouldin": float(davies_bouldin_score(X, labels)) if len(np.unique(labels)) > 1 else np.nan,
                    "bic": fitted[k].bic,
                    "stability_mean": float(stability[k].mean()),
                    "stability_sd": float(stability[k].std(ddof=1)),
                    "min_share": float(sizes.min() / len(X)),
                }
            )
    return GridResult(pd.DataFrame(rows), fitted_all)


@dataclass(frozen=True)
class Selection:
    """The chosen configuration, why it was chosen, and what an unconstrained silhouette would have picked."""

    algorithm: str
    k: int
    reason: str
    used_fallback: bool
    unconstrained_algorithm: str
    unconstrained_k: int


def select_k(
    grid: pd.DataFrame,
    *,
    stability_floor: float = STABILITY_FLOOR,
    min_share: float = MIN_SEGMENT_SHARE,
    min_segments: int = MIN_SEGMENTS,
    tolerance: float = SILHOUETTE_TOLERANCE,
) -> Selection:
    """Pick (algorithm, k) with a rule that can be stated in one sentence.

    Eligible: mean bootstrap ARI >= ``stability_floor``, smallest segment >= ``min_share`` of respondents and
    k >= ``min_segments``. Among eligible rows the best silhouette wins, and silhouettes within ``tolerance`` of
    it are a tie broken towards the smaller k.

    Why the ``min_segments`` constraint: on survey one-hot data the silhouette is highest for the coarsest splits
    (a dominant bloc versus a small group that skipped questions). Those splits are real but are not archetypes
    of *how people use and judge AI*, so the unconstrained optimum is reported alongside for transparency.
    If no row is eligible the most stable row meeting the size and k constraints is used and flagged.
    """
    valid = grid.dropna(subset=["silhouette"])
    top = valid.loc[valid["silhouette"].idxmax()]
    sized = valid[(valid["min_share"] >= min_share) & (valid["k"] >= min_segments)]
    eligible = sized[sized["stability_mean"] >= stability_floor]
    fallback = eligible.empty
    pool = sized if fallback else eligible
    if pool.empty:
        raise ValueError("no (algorithm, k) satisfies the size and minimum-segment constraints")
    if fallback:
        best = pool.loc[pool["stability_mean"].idxmax()]
        reason = (
            f"no configuration reached mean ARI {stability_floor}; took the most stable one "
            f"(ARI {best['stability_mean']:.2f}) among splits with k >= {min_segments}"
        )
    else:
        near_best = pool[pool["silhouette"] >= pool["silhouette"].max() - tolerance]
        best = near_best.sort_values(["k", "silhouette"], ascending=[True, False]).iloc[0]
        reason = (
            f"best silhouette among splits with mean ARI >= {stability_floor}, every segment >= "
            f"{min_share:.0%} and k >= {min_segments}; ties within {tolerance} go to the smaller k"
        )
    return Selection(str(best["algorithm"]), int(best["k"]), reason, fallback, str(top["algorithm"]), int(top["k"]))


def relabel_by_size(labels: np.ndarray) -> np.ndarray:
    """Renumber clusters 0, 1, ... from largest to smallest so that segment S1 is always the biggest."""
    order = np.argsort(-np.bincount(labels))
    mapping = np.empty(len(order), dtype=int)
    mapping[order] = np.arange(len(order))
    return mapping[labels]


def segment_ids(k: int) -> list[str]:
    return [f"S{i + 1}" for i in range(k)]


# ---------------------------------------------------------------------------------------------
# Profiling: indicators, prevalence, lift and names
# ---------------------------------------------------------------------------------------------
def profile_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Boolean indicator per answer, columns indexed by (group, short label).

    One indicator per answer level, per multi-select atom and per high/low reading of each ordinal question, plus a
    "skipped" flag per question. Skipped multi-select answers count as "not ticked" so that every prevalence is a
    share of the whole segment and the figures stay comparable across rows.
    """
    parts: dict[tuple[str, str], pd.Series] = {}
    for column, spec in QUESTIONS.items():
        for level in df[column].dropna().unique():
            parts[(spec.group, spec.levels.get(level, textwrap.shorten(level, 32)))] = df[column] == level
        parts[(NON_RESPONSE_GROUP, f"skipped {spec.skipped} question")] = df[column].isna()
    for block, spec in BLOCKS.items():
        atom_columns = [c for c in df.columns if c.startswith(f"{block}__")]
        for column in atom_columns:
            atom = column.split("__", 1)[1]
            parts[(spec.group, spec.atoms.get(atom, atom.replace("_", " ")))] = df[column] == 1
        parts[(NON_RESPONSE_GROUP, f"skipped {spec.skipped} question")] = df[atom_columns].isna().all(axis=1)
    for column, group, phrase, test in ORDINAL_RULES:
        parts[(group, phrase)] = test(df[column]).fillna(False)
    for column, label in SKIPPED_ORDINALS:
        parts[(NON_RESPONSE_GROUP, f"skipped {label} question")] = df[column].isna()
    indicators = pd.DataFrame(parts).astype(float)
    indicators.columns = pd.MultiIndex.from_tuples(indicators.columns, names=GROUP_COLUMNS)
    return indicators


def segment_prevalence(indicators: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Share of each segment that has each indicator; rows are segment ids S1.., columns the indicators."""
    prevalence = indicators.groupby(labels).mean()
    prevalence.index = segment_ids(len(prevalence))
    return prevalence


def name_segments(
    prevalence: pd.DataFrame,
    overall: pd.Series,
    *,
    min_lift: float = MIN_NAME_LIFT,
    min_diff: float = MIN_NAME_DIFF,
    n_terms: int = NAME_TERMS,
    max_terms: int = MAX_NAME_TERMS,
) -> dict[str, str]:
    """Name each segment after the features that most set it apart.

    Example: ``"2+ hours/day with AI · trusts if verifiable"``.

    A feature qualifies when it is at least ``min_lift`` times as common in the segment as overall *and* at least
    ``min_diff`` more common in absolute terms (the second condition keeps rare features from winning on lift
    alone). Qualifying features are ranked by that absolute difference, and only the best one per question group is
    used so a name never repeats the same question. If two segments would get the same name, more terms are added;
    any remaining clash is broken with the segment id. Names are descriptive labels for readers, nothing more.
    """
    ranked: dict[str, list[str]] = {}
    for segment, row in prevalence.iterrows():
        diff = row - overall
        qualifies = (row / overall >= min_lift) & (diff >= min_diff)
        phrases, seen_groups = [], set()
        for group, phrase in diff[qualifies].sort_values(ascending=False).index:
            if group not in seen_groups:
                seen_groups.add(group)
                phrases.append(phrase)
        ranked[str(segment)] = phrases
    for terms in range(n_terms, max_terms + 1):
        names = {seg: " · ".join(p[:terms]) or "no distinctive feature" for seg, p in ranked.items()}
        if len(set(names.values())) == len(names):
            return names
    counts = pd.Series(names).value_counts()
    return {seg: name if counts[name] == 1 else f"{name} ({seg})" for seg, name in names.items()}


def lift_table(prevalence: pd.DataFrame, overall: pd.Series) -> pd.DataFrame:
    """Segment prevalence divided by overall prevalence (1 = typical, 2 = twice as common)."""
    return prevalence.div(overall, axis=1)


def select_heatmap_rows(
    prevalence: pd.DataFrame,
    overall: pd.Series,
    n_rows: int = HEATMAP_ROWS,
    min_prevalence: float = MIN_INDICATOR_PREVALENCE,
) -> list[tuple[str, str]]:
    """The most segment-discriminating indicators, ordered so each segment's signature forms a diagonal block.

    Discrimination is the largest absolute prevalence gap to the overall rate in any segment (not the lift), so
    rare answers cannot crowd out the common ones that actually describe people.
    """
    common = overall[overall >= min_prevalence].index
    gap = (prevalence[common] - overall[common]).abs().max()
    chosen = gap.sort_values(ascending=False).index[:n_rows]
    lifts = lift_table(prevalence[chosen], overall[chosen])
    home = lifts.values.argmax(axis=0)
    peak = lifts.values.max(axis=0)
    order = sorted(range(len(chosen)), key=lambda i: (home[i], -peak[i]))
    return [chosen[i] for i in order]


# ---------------------------------------------------------------------------------------------
# External validation: sentiment by segment
# ---------------------------------------------------------------------------------------------
def cramers_v(labels: np.ndarray, outcome: np.ndarray) -> float:
    """Cramer's V (0 = independent, 1 = perfectly associated) between two categorical vectors.

    Chosen over p-values alone because with thousands of rows almost any association is "significant"; V says how
    large it is. Empty rows/columns are dropped so resamples that miss a level stay valid.
    """
    counts = contingency_matrix(labels, outcome)
    counts = counts[counts.sum(axis=1) > 0][:, counts.sum(axis=0) > 0]
    if min(counts.shape) < 2:
        return 0.0
    chi2 = stats.chi2_contingency(counts, correction=False)[0]
    return float(np.sqrt(chi2 / (counts.sum() * (min(counts.shape) - 1))))


def bootstrap_cramers_v(
    labels: np.ndarray,
    outcome: np.ndarray,
    n_boot: int = N_BOOTSTRAP_V,
    seed: int = C.SEED,
) -> tuple[float, float, float]:
    """(V, lower, upper): percentile bootstrap 95% interval for Cramer's V over respondents."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(labels), len(labels))
        draws.append(cramers_v(labels[idx], outcome[idx]))
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return cramers_v(labels, outcome), float(lo), float(hi)


@dataclass(frozen=True)
class SentimentValidation:
    """Per-segment sentiment summary plus overall association strength."""

    table: pd.DataFrame  # one row per segment
    distribution: pd.DataFrame  # segment x 5 sentiment levels, row shares
    cramers_v: tuple[float, float, float]
    kruskal_p: float


def validate_sentiment(labels: np.ndarray, df: pd.DataFrame) -> SentimentValidation:
    """Sentiment per segment: Wilson interval for the favourable share and a Holm-adjusted test against the rest.

    The test is a chi-square on favourable vs not, segment vs all other respondents, run once per segment; Holm
    controls the family-wise error across the k tests. Effect sizes are reported as percentage-point gaps.
    """
    ids = segment_ids(int(labels.max()) + 1)
    sentiment = df[C.TARGET_ORDINAL].to_numpy().astype(int)
    favorable = df[C.TARGET_BINARY].to_numpy().astype(int)
    rows, pvalues = [], []
    for i, seg in enumerate(ids):
        member = labels == i
        n, wins = int(member.sum()), int(favorable[member].sum())
        lo, hi = viz.wilson_ci(wins, n)
        rest_wins, rest_n = int(favorable.sum() - wins), int(len(labels) - n)
        pvalues.append(float(stats.chi2_contingency([[wins, n - wins], [rest_wins, rest_n - rest_wins]])[1]))
        rows.append(
            {
                "segment": seg,
                "n": n,
                "share": n / len(labels),
                "mean_sentiment": float(sentiment[member].mean()),
                "favorable": wins / n,
                "ci_lo": float(lo),
                "ci_hi": float(hi),
                "gap_vs_rest_pp": 100 * (wins / n - rest_wins / rest_n),
            }
        )
    table = pd.DataFrame(rows).set_index("segment")
    table["p_holm"] = E.holm_adjust(pvalues)
    distribution = pd.crosstab(labels, sentiment, normalize="index").reindex(
        columns=range(1, len(C.SENTIMENT_ORDER) + 1), fill_value=0.0
    )
    distribution.index = ids
    kruskal_p = float(stats.kruskal(*[sentiment[labels == i] for i in range(len(ids))]).pvalue)
    return SentimentValidation(table, distribution, bootstrap_cramers_v(labels, sentiment), kruskal_p)


# ---------------------------------------------------------------------------------------------
# Composition of segments by context
# ---------------------------------------------------------------------------------------------
def collapse_top(series: pd.Series, n_keep: int, other: str = "Other / not stated") -> pd.Series:
    """Keep the ``n_keep`` most frequent categories; fold the rest and NaN into ``other``."""
    keep = [v for v in series.value_counts().index if v != "Other"][:n_keep]
    return series.where(series.isin(keep), other)


def composition(labels: np.ndarray, categories: pd.Series, order: Sequence[object] | None = None) -> pd.DataFrame:
    """Row-normalised crosstab: share of each segment falling in each category (rows sum to 1)."""
    table = pd.crosstab(labels, categories, normalize="index")
    if order is not None:
        table = table.reindex(columns=list(order), fill_value=0.0)
    table.index = segment_ids(len(table))
    return table


# ---------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Context:
    """Everything the figure functions need, assembled once by :func:`run`."""

    grid: pd.DataFrame
    selection: Selection
    embedding: Embedding
    algorithm_labels: dict[str, np.ndarray]
    labels: np.ndarray
    names: dict[str, str]
    prevalence: pd.DataFrame
    overall: pd.Series
    sentiment: SentimentValidation
    jaccards: np.ndarray
    frame: pd.DataFrame
    map_index: np.ndarray
    map_xy: np.ndarray

    @property
    def k(self) -> int:
        return self.selection.k

    @property
    def silhouette(self) -> float:
        """Silhouette of the chosen algorithm at the chosen k (read from the evaluated grid)."""
        row = self.grid[(self.grid["algorithm"] == self.selection.algorithm) & (self.grid["k"] == self.k)]
        return float(row["silhouette"].iloc[0])

    @property
    def ids(self) -> list[str]:
        return segment_ids(self.k)

    @property
    def colors(self) -> dict[str, str]:
        return dict(zip(self.ids, SEGMENT_COLORS, strict=False))

    def label(self, seg: str, width: int = 30) -> str:
        """``"S2 · name"`` wrapped to ``width`` characters for axis labels and legends."""
        return textwrap.fill(f"{seg} · {self.names[seg]}", width, subsequent_indent="    ")


def _effect_word(v: float, n_segments: int, n_categories: int) -> str:
    """Plain-language reading of Cramer's V with Cohen's df-adjusted conventions.

    Cohen's w benchmarks (0.1 / 0.3) apply to V only for a 2-row table; with ``df* = min(rows, cols) - 1`` they
    shrink by ``sqrt(df*)``. A 5-segment table therefore calls V = 0.09 small, not negligible.
    """
    scale = float(np.sqrt(max(min(n_segments, n_categories) - 1, 1)))
    if v < V_SMALL / scale:
        return "negligible"
    return "small" if v < V_MEDIUM / scale else "moderate" if v < V_LARGE / scale else "large"


def _label_with_n(ctx: Context, seg: str, width: int) -> str:
    """Segment label followed by its training-set size, so shares can be read as counts."""
    return f"{ctx.label(seg, width)}\n(n={int(ctx.sentiment.table.loc[seg, 'n']):,})"


def _segment_mean_sentiment(ctx: Context) -> pd.Series:
    """Mean 1-5 sentiment per segment id, computed from the modelling frame."""
    values = ctx.frame[C.TARGET_ORDINAL].to_numpy()
    return pd.Series({seg: float(values[ctx.labels == i].mean()) for i, seg in enumerate(ctx.ids)})


def _title(fig: Figure, text: str, width: int = 90) -> None:
    """Left-aligned, finding-style figure title above the subtitle that ``viz.save`` adds.

    The layout is tightened first so the title, which sits outside the axes area, does not leave a gap.
    """
    fig.tight_layout()
    fig.suptitle(textwrap.fill(text, width), x=0.0, y=1.07, ha="left", va="bottom", fontsize=13, fontweight="bold")


def _stacked_bars(
    ax: plt.Axes, table: pd.DataFrame, labels: list[str], colors: Sequence[str], min_label_share: float = 0.07
) -> None:
    """Horizontal 100% stacked bars (one per row) with percentage labels on segments large enough to hold them."""
    left = np.zeros(len(table))
    positions = np.arange(len(table))
    for column, color in zip(table.columns, colors, strict=False):
        share = table[column].to_numpy()
        ax.barh(positions, share, left=left, color=color, edgecolor="white", linewidth=0.8, label=str(column))
        for y, (start, width) in enumerate(zip(left, share, strict=True)):
            if width >= min_label_share:
                ax.text(
                    start + width / 2,
                    y,
                    f"{width:.0%}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="white" if color not in (viz.GREY, "#c9ced6") else viz.INK,
                )
        left += share
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(False)


def fig_k_selection(ctx: Context) -> str:
    """Four validity criteria across k for the three algorithms, with the eligibility rule drawn on."""
    panels = [
        ("silhouette", "Silhouette\n(higher = better separated)", 1.0),
        ("davies_bouldin", "Davies-Bouldin index\n(lower = better)", 1.0),
        ("bic", "BIC of Gaussian mixture, thousands\n(lower = better)", 1e3),
        ("stability_mean", "Bootstrap stability, mean ARI\n(higher = more reproducible)", 1.0),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), sharex=True)
    sel = ctx.selection
    for ax, (metric, ylabel, scale) in zip(axes.ravel(), panels, strict=True):
        for name, group in ctx.grid.groupby("algorithm", sort=False):
            if group[metric].isna().all():
                continue
            ax.plot(group["k"], group[metric] / scale, marker="o", ms=4.5, color=ALGORITHM_COLORS[name], label=name)
            if metric == "stability_mean":
                ax.fill_between(
                    group["k"],
                    (group[metric] - group["stability_sd"]) / scale,
                    np.minimum(group[metric] + group["stability_sd"], 1.0) / scale,  # ARI cannot exceed 1
                    color=ALGORITHM_COLORS[name],
                    alpha=0.12,
                )
        ax.axvspan(K_VALUES[0] - 0.5, MIN_SEGMENTS - 0.5, color=viz.GRID, alpha=0.7, lw=0)
        ax.axvline(sel.k, color=viz.INK, ls="--", lw=1.2)
        ax.set_ylabel(ylabel)
    stab = axes[1, 1]
    stab.axhline(STABILITY_FLOOR, color=viz.RED, ls=":", lw=1.4)
    stab.set_ylim(top=1.03)
    stab.text(
        K_VALUES[0] - 0.4,
        STABILITY_FLOOR - 0.01,
        f"floor {STABILITY_FLOOR}",
        color=viz.RED,
        ha="left",
        va="top",
        fontsize=9,
    )
    axes[0, 0].text(
        sel.k - 0.1,
        axes[0, 0].get_ylim()[1],
        f"chosen k = {sel.k} ",
        ha="right",
        va="top",
        fontsize=9.5,
        fontweight="bold",
    )
    axes[0, 0].text(
        MIN_SEGMENTS - 0.6,
        axes[0, 0].get_ylim()[0],
        "below minimum\nk ",
        ha="right",
        va="bottom",
        fontsize=8.5,
        color=viz.MUTED,
    )
    for ax in axes[1]:
        ax.set_xlabel("Number of segments (k)")
        ax.set_xticks(K_VALUES)
    axes[0, 0].legend(title="Algorithm", loc="upper right")
    _title(
        fig,
        f"{sel.algorithm} with k = {sel.k} is the best-separated split among those that pass the rules "
        f"(stability ARI >= {STABILITY_FLOOR}, every segment >= {MIN_SEGMENT_SHARE:.0%}, k >= {MIN_SEGMENTS}); "
        f"its silhouette of {ctx.silhouette:.2f} is only {_structure_strength(ctx.silhouette)}",
        width=100,
    )
    return viz.save(
        fig,
        "fig_seg_01_k_selection",
        subtitle="Shaded: k below the minimum (k = 2-3 score higher but are too coarse). "
        "Dashed: chosen k. Band: +/-1 SD over bootstrap pairs.",
    )


def _agreement_headline(agreement: pd.DataFrame, k: int) -> str:
    """Name the most and least similar algorithm pairs instead of quoting an unlabeled ARI range."""
    names = list(agreement.index)
    pairs = [(agreement.iat[i, j], names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))]
    best, worst = max(pairs), min(pairs)
    return (
        f"At k = {k}, {best[1]} and {best[2]} agree most (ARI {best[0]:.2f}); "
        f"{worst[1]} and {worst[2]} agree least (ARI {worst[0]:.2f})"
    )


def fig_algorithm_comparison(ctx: Context) -> str:
    """Algorithms side by side at the chosen k: separation, reproducibility and agreement between partitions."""
    at_k = ctx.grid[ctx.grid["k"] == ctx.k].set_index("algorithm")
    names = list(at_k.index)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    y = np.arange(len(names))
    colors = [ALGORITHM_COLORS[n] for n in names]
    axes[0].barh(y, at_k["silhouette"], color=colors)
    axes[0].set_xlabel("Silhouette (higher = better separated)")
    axes[1].barh(
        y, at_k["stability_mean"], xerr=at_k["stability_sd"], color=colors, error_kw={"ecolor": viz.INK, "capsize": 3}
    )
    axes[1].axvline(STABILITY_FLOOR, color=viz.RED, ls=":", lw=1.4)
    axes[1].set_xlabel("Bootstrap stability, mean ARI +/- 1 SD (higher = better)")
    axes[1].set_xlim(0, 1.02)
    for ax, column in zip(axes[:2], ("silhouette", "stability_mean"), strict=True):
        ax.set_yticks(y, names)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        for pos, value in zip(y, at_k[column], strict=True):
            spread = at_k["stability_sd"].loc[names[pos]] if column == "stability_mean" else 0.0
            ax.text(value + spread, pos, f" {value:.2f}", va="center", fontsize=9.5)
    axes[1].set_yticklabels([])
    agreement = pd.DataFrame(
        [[adjusted_rand_score(ctx.algorithm_labels[a], ctx.algorithm_labels[b]) for b in names] for a in names],
        index=names,
        columns=names,
    )
    image = axes[2].imshow(agreement, cmap=ASSOCIATION_CMAP, vmin=0, vmax=1)
    axes[2].set_xticks(range(len(names)), names, rotation=20, ha="right")
    axes[2].set_yticks(range(len(names)), names)
    axes[2].grid(False)
    for i in range(len(names)):
        for j in range(len(names)):
            axes[2].text(
                j,
                i,
                f"{agreement.iat[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=10,
                color="white" if agreement.iat[i, j] > 0.75 else viz.INK,
            )
    axes[2].set_xlabel("Agreement between partitions (ARI)")
    fig.colorbar(image, ax=axes[2], fraction=0.046, pad=0.03)
    _title(fig, _agreement_headline(agreement, ctx.k), width=110)
    return viz.save(
        fig,
        "fig_seg_02_algorithm_comparison",
        subtitle=f"All metrics at k = {ctx.k}; dotted line: stability floor used by the selection rule.",
    )


def fig_scree(ctx: Context) -> str:
    """Variance carried by each SVD axis, and the cumulative share that fixed the embedding's size."""
    explained = ctx.embedding.explained
    n_keep = ctx.embedding.n_components
    axis = np.arange(1, len(explained) + 1)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.bar(axis, 100 * explained, color=[viz.BLUE if i <= n_keep else viz.GREY for i in axis])
    ax.set_xlabel("SVD component")
    ax.set_ylabel("Variance explained per component (%)")
    cumulative_ax = ax.twinx()
    cumulative_ax.plot(axis, 100 * np.cumsum(explained), color=viz.ORANGE, marker="o", ms=3.5)
    cumulative_ax.axhline(100 * EXPLAINED_VARIANCE_TARGET, color=viz.ORANGE, ls=":", lw=1.2)
    cumulative_ax.set_ylabel("Cumulative variance explained (%)", color=viz.ORANGE)
    cumulative_ax.set_ylim(0, 100)
    cumulative_ax.grid(False)
    cumulative_ax.spines["right"].set_visible(True)
    kept = 100 * explained[:n_keep].sum()
    ax.annotate(
        f"{n_keep} components kept\n({kept:.0f}% of variance)",
        xy=(n_keep, 100 * explained[n_keep - 1]),
        xytext=(n_keep + 3, 100 * explained[0] * 0.3),
        arrowprops={"arrowstyle": "->", "color": viz.INK},
        fontsize=10,
    )
    ax.set_xlim(0.3, len(explained) + 0.7)
    _title(
        fig, f"{n_keep} SVD axes keep {kept:.0f}% of the variance in {ctx.embedding.n_encoded_features} one-hot columns"
    )
    return viz.save(
        fig,
        "fig_seg_03_scree_variance",
        subtitle=f"Blue bars: components used for clustering. Dotted: "
        f"{EXPLAINED_VARIANCE_TARGET:.0%} cumulative-variance target.",
    )


def _map_axes(figsize: tuple[float, float] = (9.5, 7.2)) -> tuple[Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlabel("t-SNE dimension 1 (arbitrary units)")
    ax.set_ylabel("t-SNE dimension 2 (arbitrary units)")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    return fig, ax


def fig_map_by_segment(ctx: Context) -> str:
    """2D t-SNE map of a respondent subsample coloured by segment."""
    fig, ax = _map_axes()
    labels = ctx.labels[ctx.map_index]
    for i, seg in enumerate(ctx.ids):
        points = ctx.map_xy[labels == i]
        ax.scatter(
            points[:, 0], points[:, 1], s=7, alpha=0.55, color=ctx.colors[seg], linewidths=0, label=ctx.label(seg)
        )
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), markerscale=3, title="Segment (largest first)")
    silhouette = ctx.silhouette
    _title(
        fig,
        f"Each segment fills its own regions of the t-SNE map, yet cluster separation is only "
        f"{_structure_strength(silhouette)} (silhouette {silhouette:.2f})",
        width=80,
    )
    return viz.save(
        fig,
        "fig_seg_04_map_by_segment",
        subtitle=f"t-SNE of {len(ctx.map_index):,} training respondents: local neighbourhoods are meaningful, "
        f"gaps between groups are not.",
    )


def fig_map_by_sentiment(ctx: Context) -> str:
    """The same map coloured by mean sentiment in hexagonal bins (sentiment was never used to cluster)."""
    fig, ax = _map_axes(figsize=(9, 7.2))
    sentiment = ctx.frame[C.TARGET_ORDINAL].to_numpy()[ctx.map_index]
    centre = float(ctx.frame[C.TARGET_ORDINAL].mean())
    norm = TwoSlopeNorm(vcenter=centre, vmin=centre - 1.0, vmax=centre + 1.0)
    hexes = ax.hexbin(
        ctx.map_xy[:, 0],
        ctx.map_xy[:, 1],
        C=sentiment,
        reduce_C_function=np.mean,
        gridsize=HEX_GRIDSIZE,
        mincnt=HEX_MIN_COUNT,
        cmap=DIVERGING,
        norm=norm,
        linewidths=0.2,
        edgecolors="white",
    )
    cbar = fig.colorbar(hexes, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label(f"Mean sentiment per hexagon (1-5); white = overall mean {centre:.2f}")
    labels = ctx.labels[ctx.map_index]
    for i, seg in enumerate(ctx.ids):
        centre_xy = np.median(ctx.map_xy[labels == i], axis=0)
        ax.text(
            *centre_xy,
            seg,
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color=viz.INK,
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": viz.GREY, "alpha": 0.9},
        )
    means = _segment_mean_sentiment(ctx)
    _title(
        fig,
        f"Sentiment was not used to cluster, yet segment means range from {means.min():.2f} ({means.idxmin()}) "
        f"to {means.max():.2f} ({means.idxmax()}) on the 1-5 scale",
        width=80,
    )
    return viz.save(
        fig,
        "fig_seg_05_map_by_sentiment",
        subtitle=f"Hexagons with fewer than {HEX_MIN_COUNT} respondents are blank; sparse ones are noisy. "
        f"Boxes: median position of each segment.",
    )


def fig_lift_heatmap(ctx: Context) -> str:
    """Prevalence and lift of the most discriminating answers in each segment."""
    rows = select_heatmap_rows(ctx.prevalence, ctx.overall)
    prevalence = ctx.prevalence[rows]
    lift = lift_table(prevalence, ctx.overall[rows])
    log_lift = np.log2(np.clip(lift.to_numpy().T, MIN_PLOTTED_LIFT, None))
    limit = float(np.log2(2.5))
    fig, ax = plt.subplots(figsize=(3.2 + 1.9 * ctx.k, 0.36 * len(rows) + 2.4))
    image = ax.imshow(log_lift, cmap=DIVERGING, norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
    for i in range(len(rows)):
        for j in range(ctx.k):
            ax.text(j, i, f"{prevalence.iat[j, i]:.0%}", ha="center", va="center", fontsize=8.5, color=viz.INK)
    ax.set_yticks(range(len(rows)), [f"{group}: {phrase}" for group, phrase in rows], fontsize=9)
    ax.set_xticks(range(ctx.k), [ctx.label(s, 22) for s in ctx.ids], fontsize=8.5)
    ax.xaxis.tick_top()
    ax.grid(False)
    cbar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02, ticks=np.log2([0.4, 0.7, 1, 1.5, 2.5]))
    cbar.ax.set_yticklabels(["0.4x", "0.7x", "1x", "1.5x", "2.5x"])
    cbar.set_label("Lift vs all respondents (blue = more common)")
    skipped = sum(group == NON_RESPONSE_GROUP for group, _ in rows)
    _title(
        fig,
        f"{skipped} of the {len(rows)} most distinguishing answers are skipped questions; "
        f"the rest separate AI use intensity, review habits and problems hit",
        width=95,
    )
    return viz.save(
        fig,
        "fig_seg_06_feature_lift",
        subtitle="Cell text: % of the segment with that answer. "
        "Skipped-question rows partly define the segments, so they differ by construction.",
    )


def fig_sentiment_by_segment(ctx: Context) -> str:
    """Sentiment distribution per segment (left) and favourable share with Wilson 95% CIs (right)."""
    table, dist = ctx.sentiment.table, ctx.sentiment.distribution
    labels = [ctx.label(s, 28) for s in ctx.ids]
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12.5, 0.9 * ctx.k + 2.6), sharey=True, gridspec_kw={"width_ratios": [1.5, 1]}
    )
    dist = dist.rename(columns=dict(enumerate(C.SENTIMENT_ORDER, start=1)))
    _stacked_bars(left, dist, labels, viz.SENTIMENT_COLORS, min_label_share=0.05)
    left.set_xlabel("Share of segment (%)")
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, title="Sentiment toward AI tools")
    y = np.arange(ctx.k)
    overall = float(ctx.frame[C.TARGET_BINARY].mean())
    right.hlines(y, table["ci_lo"], table["ci_hi"], color=viz.INK, lw=2)
    right.scatter(table["favorable"], y, color=[ctx.colors[s] for s in ctx.ids], s=70, zorder=3, edgecolor=viz.INK)
    right.axvline(overall, color=viz.MUTED, ls="--", lw=1.2)
    right.text(overall, -0.65, f"all segments {overall:.0%}", ha="center", va="bottom", fontsize=9, color=viz.MUTED)
    for pos, seg in zip(y, ctx.ids, strict=True):
        row = table.loc[seg]
        right.text(row["ci_hi"] + 0.012, pos, f"{row['favorable']:.0%}  (n={int(row['n']):,})", va="center", fontsize=9)
    right.set_xlim(0.2, 1.0)
    right.set_xticks([0.2, 0.4, 0.6, 0.8])  # no 100% tick: it would touch the left panel's 100% label
    right.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    right.set_xlabel("Favorable share (somewhat/very favorable), Wilson 95% CI")
    right.grid(axis="y", visible=False)
    right.tick_params(left=False)
    low, high = table["favorable"].idxmin(), table["favorable"].idxmax()
    v, v_lo, v_hi = ctx.sentiment.cramers_v
    _title(
        fig,
        f"Favorable sentiment ranges from {table.loc[low, 'favorable']:.0%} ({low}) to "
        f"{table.loc[high, 'favorable']:.0%} ({high}) across segments: a "
        f"{_effect_word(v, ctx.k, len(C.SENTIMENT_ORDER))} association (Cramer's V = {v:.2f})",
        width=95,
    )
    return viz.save(
        fig,
        "fig_seg_07_sentiment_by_segment",
        subtitle=f"External validation: sentiment was excluded from "
        f"clustering. Cramer's V = {v:.2f} (95% bootstrap CI {v_lo:.2f}-{v_hi:.2f}); Kruskal-Wallis p = "
        f"{ctx.sentiment.kruskal_p:.1e}.",
    )


def fig_composition_role(ctx: Context) -> str:
    """Role mix inside each segment."""
    roles = collapse_top(ctx.frame["Role"], N_ROLE_CATEGORIES)
    order = [r for r in roles.value_counts().index if r != "Other / not stated"] + ["Other / not stated"]
    table = composition(ctx.labels, roles, order)
    fig, ax = plt.subplots(figsize=(11.5, 0.8 * ctx.k + 2.6))
    _stacked_bars(ax, table, [_label_with_n(ctx, s, 34) for s in ctx.ids], [*viz.CYCLE[:N_ROLE_CATEGORIES], viz.GREY])
    ax.set_xlabel("Share of segment (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, title="Role")
    v = cramers_v(ctx.labels, roles.to_numpy())
    _title(
        fig,
        f"Role mix by segment: association between role and segment is {_effect_word(v, ctx.k, len(order))} "
        f"(Cramer's V = {v:.2f})",
        width=95,
    )
    return viz.save(
        fig,
        "fig_seg_08_composition_role",
        subtitle=f"Roles outside the {N_ROLE_CATEGORIES} most common are "
        f"grouped with 'Other' and missing answers. Training respondents only.",
    )


def fig_composition_age_experience(ctx: Context) -> str:
    """Age mix (left) and years of professional experience (right) per segment."""
    age = ctx.frame["age"].map(lambda a: AGE_LABELS.get(int(a)) if pd.notna(a) else None)
    known = age.notna().to_numpy()
    table = composition(ctx.labels[known], age[known], list(AGE_LABELS.values()))
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12.5, 0.85 * ctx.k + 2.8), sharey=True, gridspec_kw={"width_ratios": [1.5, 1]}
    )
    ramp = [plt.cm.Blues(0.25 + 0.7 * i / (len(AGE_LABELS) - 1)) for i in range(len(AGE_LABELS))]
    _stacked_bars(left, table, [ctx.label(s, 28) for s in ctx.ids], ramp)
    left.set_xlabel("Share of segment (%)")
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=7, title="Age group (years)", fontsize=8.5)
    experience = ctx.frame["work_exp"].to_numpy()
    y = np.arange(ctx.k)
    for pos, seg in zip(y, ctx.ids, strict=True):
        values = experience[(ctx.labels == pos) & ~np.isnan(experience)]
        q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
        right.hlines(pos, q1, q3, color=ctx.colors[seg], lw=7, alpha=0.8)
        right.scatter(median, pos, color="white", edgecolor=viz.INK, s=55, zorder=3)
        right.text(q3 + 0.8, pos, f"median {median:.0f}", va="center", fontsize=9)
    overall_median = float(np.nanmedian(experience))
    right.axvline(overall_median, color=viz.MUTED, ls="--", lw=1.2)
    right.text(
        overall_median,
        -0.65,
        f"overall median {overall_median:.0f}",
        ha="center",
        va="bottom",
        fontsize=9,
        color=viz.MUTED,
    )
    right.set_xlabel("Years of professional experience (bar: quartiles, dot: median)")
    right.set_xlim(0, 45)
    right.tick_params(left=False)
    right.grid(axis="y", visible=False)
    medians = [np.nanmedian(experience[ctx.labels == i]) for i in range(ctx.k)]
    _title(
        fig,
        f"Segment medians of professional experience span {min(medians):.0f} to {max(medians):.0f} years; "
        f"{ctx.ids[int(np.argmin(medians))]} is the least experienced",
        width=95,
    )
    return viz.save(
        fig,
        "fig_seg_09_composition_age_experience",
        subtitle="Respondents who did not report age or experience are left out of the respective panel.",
    )


def fig_size_stability(ctx: Context) -> str:
    """Segment size (left) and how reliably each segment reappears under resampling (right)."""
    sizes = ctx.sentiment.table
    mean_j = ctx.jaccards.mean(axis=0)
    lo_j, hi_j = np.quantile(ctx.jaccards, [0.05, 0.95], axis=0)
    labels = [ctx.label(s, 30) for s in ctx.ids]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 0.8 * ctx.k + 2.6), sharey=True)
    y = np.arange(ctx.k)
    left.barh(y, 100 * sizes["share"], color=[ctx.colors[s] for s in ctx.ids])
    for pos, seg in zip(y, ctx.ids, strict=True):
        left.text(
            100 * sizes.loc[seg, "share"],
            pos,
            f"  {sizes.loc[seg, 'share']:.0%}  (n={int(sizes.loc[seg, 'n']):,})",
            va="center",
            fontsize=9,
        )
    left.set_yticks(y, labels)
    left.invert_yaxis()
    left.set_xlim(0, 100 * sizes["share"].max() * 1.35)
    left.set_xlabel("Share of training respondents (%)")
    left.grid(axis="y", visible=False)
    right.hlines(y, lo_j, hi_j, color=viz.INK, lw=2)
    right.scatter(mean_j, y, color=[ctx.colors[s] for s in ctx.ids], s=70, edgecolor=viz.INK, zorder=3)
    for threshold, text in ((JACCARD_STABLE, "stable"), (JACCARD_PATTERN, "fuzzy")):
        right.axvline(threshold, color=viz.RED, ls=":", lw=1.2)
        right.text(threshold, -0.7, f"{text} ({threshold:.2f}) ", color=viz.RED, ha="right", va="bottom", fontsize=8.5)
    right.set_xlim(0.2, 1.02)
    right.tick_params(left=False)
    right.set_xlabel(f"Jaccard recovery over {len(ctx.jaccards)} bootstrap refits (dot: mean, bar: 5th-95th pct)")
    right.grid(axis="y", visible=False)
    weakest = ctx.ids[int(mean_j.argmin())]
    if mean_j.min() >= JACCARD_PATTERN:
        weakest_lo = float(lo_j[int(mean_j.argmin())])
        headline = (
            f"On average all {ctx.k} segments reappear under resampling; {weakest} is the least reliable "
            f"(Jaccard {mean_j.min():.2f}, 5th percentile {weakest_lo:.2f})"
        )
    else:
        headline = f"{weakest} does not reliably reappear under resampling (Jaccard {mean_j.min():.2f})"
    _title(fig, headline, width=95)
    return viz.save(
        fig,
        "fig_seg_10_size_stability",
        subtitle="Cluster-wise Jaccard (Hennig 2007): above 0.75 the segment "
        "is stable, 0.60-0.75 indicates a real but fuzzy pattern, below 0.60 it is weakly supported.",
    )


FIGURES = (
    fig_k_selection,
    fig_algorithm_comparison,
    fig_scree,
    fig_map_by_segment,
    fig_map_by_sentiment,
    fig_lift_heatmap,
    fig_sentiment_by_segment,
    fig_composition_role,
    fig_composition_age_experience,
    fig_size_stability,
)


# ---------------------------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------------------------
def _structure_strength(silhouette: float) -> str:
    if silhouette >= SILHOUETTE_STRONG:
        return "strong"
    return "weak" if silhouette >= SILHOUETTE_WEAK else "none"


def _map_coordinates(embedding: Embedding, seed: int = C.SEED) -> tuple[np.ndarray, np.ndarray]:
    """Row indices of a random subsample and its 2D t-SNE coordinates (PCA-initialised for a stable global layout)."""
    rng = np.random.default_rng(seed)
    size = min(TSNE_SAMPLE, len(embedding.scores))
    index = np.sort(rng.choice(len(embedding.scores), size, replace=False))
    xy = TSNE(2, perplexity=TSNE_PERPLEXITY, init="pca", random_state=seed, n_jobs=MAX_THREADS).fit_transform(
        embedding.scores[index]
    )
    return index, xy


def _segment_records(ctx: Context, lift: pd.DataFrame) -> list[dict]:
    """One JSON-ready record per segment: size, name, stability, sentiment and strongest features."""
    sent, records = ctx.sentiment.table, []
    for i, seg in enumerate(ctx.ids):
        top = (ctx.prevalence.loc[seg] - ctx.overall).sort_values(ascending=False).head(TOP_FEATURES_REPORTED)
        member = ctx.labels == i
        records.append(
            {
                "id": seg,
                "name": ctx.names[seg],
                "n": int(sent.loc[seg, "n"]),
                "share": round(float(sent.loc[seg, "share"]), 4),
                "jaccard_stability": round(float(ctx.jaccards[:, i].mean()), 3),
                "favorable": round(float(sent.loc[seg, "favorable"]), 4),
                "favorable_ci95": [round(float(sent.loc[seg, "ci_lo"]), 4), round(float(sent.loc[seg, "ci_hi"]), 4)],
                "mean_sentiment": round(float(sent.loc[seg, "mean_sentiment"]), 3),
                "gap_vs_rest_pp": round(float(sent.loc[seg, "gap_vs_rest_pp"]), 1),
                "p_holm_vs_rest": float(f"{sent.loc[seg, 'p_holm']:.3g}"),
                "median_work_experience_years": float(np.nanmedian(ctx.frame["work_exp"].to_numpy()[member])),
                "top_features": [
                    {
                        "feature": f"{g}: {p}",
                        "prevalence": round(float(ctx.prevalence.loc[seg, (g, p)]), 3),
                        "lift": round(float(lift.loc[seg, (g, p)]), 2),
                    }
                    for g, p in top.index
                ],
            }
        )
    return records


def run() -> dict:
    """Cluster, select k, profile, validate against sentiment, draw all figures, write ``artifacts/segments.json``."""
    started = time.time()
    with threadpool_limits(limits=MAX_THREADS):
        frame = P.load_train()
        columns = [c for family in CLUSTER_FAMILIES for c in F.family_columns(frame)[family]]
        embedding = embed(frame, columns)
        result = evaluate_grid(embedding.scores)
        selection = select_k(result.table)
        k = selection.k

        chosen = result.fitted[selection.algorithm][k]
        raw_labels = chosen.predict(embedding.scores)
        labels = relabel_by_size(raw_labels)
        algorithm_labels = {name: fitted[k].predict(embedding.scores) for name, fitted in result.fitted.items()}
        jaccards = segment_jaccards(FITTERS[selection.algorithm], embedding.scores, k, labels)

        indicators = profile_indicators(frame)
        prevalence = segment_prevalence(indicators, labels)
        overall = indicators.mean()
        names = name_segments(prevalence, overall)
        sentiment = validate_sentiment(labels, frame)
        map_index, map_xy = _map_coordinates(embedding)

    ctx = Context(
        result.table,
        selection,
        embedding,
        algorithm_labels,
        labels,
        names,
        prevalence,
        overall,
        sentiment,
        jaccards,
        frame,
        map_index,
        map_xy,
    )
    figures = [Path(make(ctx)).stem for make in FIGURES]
    return _write_artifact(ctx, columns, figures, time.time() - started)


def _write_artifact(ctx: Context, columns: list[str], figures: list[str], seconds: float) -> dict:
    """Assemble and save the results dictionary the report reads."""
    sel, sent = ctx.selection, ctx.sentiment
    chosen_row = ctx.grid[(ctx.grid["algorithm"] == sel.algorithm) & (ctx.grid["k"] == sel.k)].iloc[0]
    unconstrained = ctx.grid[
        (ctx.grid["algorithm"] == sel.unconstrained_algorithm) & (ctx.grid["k"] == sel.unconstrained_k)
    ].iloc[0]
    roles = collapse_top(ctx.frame["Role"], N_ROLE_CATEGORIES)
    age = ctx.frame["age"]
    experience_groups = [ctx.frame["work_exp"].to_numpy()[ctx.labels == i] for i in range(ctx.k)]
    experience_groups = [g[~np.isnan(g)] for g in experience_groups]
    lift = lift_table(ctx.prevalence, ctx.overall)
    v, v_lo, v_hi = sent.cramers_v
    gaps = sent.table["favorable"]
    results = {
        "module": "segments",
        "data": {
            "rows": len(ctx.frame),
            "clustering_columns": len(columns),
            "families": list(CLUSTER_FAMILIES),
            "sentiment_used_for_clustering": False,
        },
        "embedding": {
            "encoded_features": ctx.embedding.n_encoded_features,
            "components": ctx.embedding.n_components,
            "variance_explained": round(float(ctx.embedding.explained[: ctx.embedding.n_components].sum()), 3),
            "variance_target": EXPLAINED_VARIANCE_TARGET,
        },
        "selection": {
            "algorithm": sel.algorithm,
            "k": sel.k,
            "rule": sel.reason,
            "used_fallback": sel.used_fallback,
            "silhouette": round(float(chosen_row["silhouette"]), 3),
            "davies_bouldin": round(float(chosen_row["davies_bouldin"]), 3),
            "stability_ari": round(float(chosen_row["stability_mean"]), 3),
            "structure_strength": _structure_strength(float(chosen_row["silhouette"])),
            "unconstrained_silhouette_best": {
                "algorithm": sel.unconstrained_algorithm,
                "k": sel.unconstrained_k,
                "silhouette": round(float(unconstrained["silhouette"]), 3),
            },
        },
        "grid": ctx.grid.round(4).replace({np.nan: None}).to_dict(orient="records"),
        "algorithm_agreement_ari": {
            f"{a} vs {b}": round(float(adjusted_rand_score(ctx.algorithm_labels[a], ctx.algorithm_labels[b])), 3)
            for i, a in enumerate(ctx.algorithm_labels)
            for b in list(ctx.algorithm_labels)[i + 1 :]
        },
        "segments": _segment_records(ctx, lift),
        "sentiment_validation": {
            "cramers_v": round(v, 3),
            "cramers_v_ci95": [round(v_lo, 3), round(v_hi, 3)],
            "kruskal_wallis_p": float(f"{sent.kruskal_p:.3g}"),
            "favorable_range": [round(float(gaps.min()), 3), round(float(gaps.max()), 3)],
            "overall_favorable": round(float(ctx.frame[C.TARGET_BINARY].mean()), 4),
            "interval": "Wilson 95%; p-values Holm-adjusted across segments",
        },
        "composition_association": {
            "role_cramers_v": round(cramers_v(ctx.labels, roles.to_numpy()), 3),
            "age_cramers_v": round(
                cramers_v(ctx.labels[age.notna().to_numpy()], age.dropna().to_numpy().astype(int)), 3
            ),
            "experience_kruskal_p": float(f"{stats.kruskal(*experience_groups).pvalue:.3g}"),
        },
        "figures": figures,
        "runtime_seconds": round(seconds),
        "caveats": [
            "Observational survey data: segments and their sentiment gaps are associations, not causes.",
            "Only respondents who answered the sentiment question are included; segments describe them, not all "
            "developers.",
            (
                "Trust and reasons-for-avoiding-AI are clustering features and overlap conceptually with sentiment, so "
                "the sentiment validation is not fully independent of how segments were defined."
            ),
            "Item non-response forms its own segment: part of the structure reflects who skipped questions.",
            (
                "Silhouettes are low for survey data (see selection.structure_strength): segments are regions of a "
                "continuum, and their stability does not prove they are natural types."
            ),
            "Segment names are generated from the most distinctive answers and are labels for readers, not theory.",
            "Bootstrap stability covers the clustering step on a fixed SVD embedding, not the embedding itself.",
        ],
    }
    C.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (C.ARTIFACTS / "segments.json").write_text(json.dumps(results, indent=2, default=float))
    return {key: results[key] for key in ("selection", "sentiment_validation", "figures")} | {
        "segments": [(s["id"], s["name"], s["share"], s["favorable"]) for s in results["segments"]]
    }


if __name__ == "__main__":
    print(run())
