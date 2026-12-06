"""Exploratory analysis: who answers the AI-sentiment question, and what separates favorable from the rest?

Question
--------
Before any model is fitted, what does the survey say about developer sentiment toward AI tools, and how far
can that picture be trusted given that only a self-selected subset of respondents ever answered the question?

Method
------
Every rate that involves sentiment is computed on the *training* frame only (the sealed test split is never
opened) and carries a 95% Wilson score interval, which behaves well for small groups and rates near 0 or 1.
Differences between groups use Newcombe's hybrid-score interval built from the same Wilson bounds, and the
family of pain-point comparisons is Holm-corrected. Selection into the sample (the survey funnel, who skipped
what) is measured on the full cleaned table, because those counts do not depend on the label. The association
matrix mixes three measures (bias-corrected Cramer's V, the correlation ratio and absolute Spearman rho) so
numeric, ordinal and categorical columns can sit in one picture. Results are written to
``artifacts/eda.json`` and sixteen figures to ``reports/figures``.

Assumptions
-----------
* Respondents with a usable label are a self-selected sample; every rate here describes *answerers*. The
  artifact adds worst-case (Manski) bounds for everyone who reached the AI section so the gap is explicit.
* The association measures are not on a common scale, so the matrix ranks and compares them but does not claim
  that 0.3 of one kind equals 0.3 of another.
* Observational survey data: associations, never causal effects.
"""

from __future__ import annotations

import json
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, PercentFormatter
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest

from . import config as C
from . import pipeline as P
from . import viz
from .evaluate import holm_adjust
from .viz import BLUE, GREY, INK, MUTED, ORANGE, PURPLE, SENTIMENT_COLORS, TEAL

ARTIFACT_PATH = C.ARTIFACTS / "eda.json"

# ---------------------------------------------------------------------------------------------
# Thresholds and sizes (named so a reader can see what each choice means)
# ---------------------------------------------------------------------------------------------
MIN_GROUP_N = 30  # smallest group whose rate is drawn; below this a Wilson interval is mostly noise
MIN_CELL_N = 30  # smallest cell of the usage x trust grid that is coloured
MIN_RANKED_N = 100  # a group must be this large to be called "strongest" or "weakest"
MIN_PAIR_N = 200  # pairs of columns with fewer joint answers get no association value
MIN_COMBO_N = 100  # tool-type combinations rarer than this are left out of the combination figure
N_BOOT = 1000  # bootstrap resamples for Spearman intervals
ALPHA = 0.05  # family-wise error level for the Holm-corrected pain-point comparisons
TOP_N_RANKED = 5  # how many strongest and weakest groups the artifact lists
TOP_N_COMBOS = 10  # tool combinations shown
TOP_N_ASSOCIATIONS = 8  # associations with the target listed in the artifact
SMALL_LABEL_SHARE = 0.04  # stacked-bar segments thinner than this get no in-bar percentage
FLAT_TREND = 0.03  # first-to-last change in rate below this is described as "flat"
LABEL_WRAP = 34  # characters per line for long category labels
STRUCTURAL_SHARE = 0.9  # a question blank for this share of non-entrants is "AI-section only"

YEARS_CODE_EDGES = [0, 5, 10, 20, 30, C.MAX_YEARS + 1]
YEARS_CODE_LABELS = ["<5", "5-9", "10-19", "20-29", "30+"]
JOB_SAT_EDGES = [0, 5, 7, 8, 9, 11]
JOB_SAT_LABELS = ["0-4", "5-6", "7", "8", "9-10"]

AGE_LABELS = {1: "<18", 2: "18-24", 3: "25-34", 4: "35-44", 5: "45-54", 6: "55-64", 7: "65+"}
AI_DAILY_LABELS = {0: "None", 1: "<1 h,\nnot daily", 2: "<1 h,\nevery day", 3: "1-2 h", 4: "2-4 h", 5: "4+ h"}
TRUST_ORDER = [
    "I do not trust it for most work tasks",
    "I trust it for low-risk work tasks only",
    "I trust it when I can easily verify the output",
    "I trust it for many tasks, but not important work decisions",
    "I trust it for many tasks, including important work decisions",
]
COUNTRY_SHORT = {
    "United States of America": "United States",
    "United Kingdom of Great Britain and Northern Ireland": "United Kingdom",
    "Russian Federation": "Russia",
    "Iran, Islamic Republic of...": "Iran",
}
DISRUPTION_LABELS = {
    "hallucinated_package_config": "Hallucinated packages or configs",
    "hard_to_review_generated_code": "Generated code is hard to review",
    "incorrect_or_stale_internal_knowledge": "Wrong or stale internal knowledge",
    "licensing_source_uncertainty": "Licensing or source uncertainty",
    "missing_context": "Missing context",
    "other_please_specify": "Other",
    "outdated_apis": "Outdated APIs",
    "plausible_but_wrong_code": "Plausible but wrong code",
    "poor_debugging_path": "Poor debugging path",
    "security_privacy_issue": "Security or privacy issue",
}
TOOL_LABELS = {
    "ai_coding_assistants_or_coding_agents": "Coding assistant",
    "general_purpose_ai_chat_tools": "Chat tool",
    "ai_agents_or_automated_workflows": "Agents",
    "internal_ai_tools_built_by_my_company": "Internal tool",
    "i_don_t_use_ai_tools": "No AI tools",
}
COLUMN_LABELS = {
    "age": "Age",
    "years_code": "Years coding",
    "work_exp": "Years of work experience",
    "job_sat": "Job satisfaction",
    "ai_daily": "Daily AI hours",
    "ai_complex": "AI on complex tasks",
    "knowledge_source_ai": "AI as knowledge source",
    "org_size": "Organisation size",
    "ai_freq_1": "AI frequency, item 1",
    "ai_freq_2": "AI frequency, item 2",
    "ai_freq_3": "AI frequency, item 3",
    "ai_freq_4": "AI frequency, item 4",
    "AISelect": "AI tools used (multi-select)",
    "Disruption": "Pain points (multi-select)",
    "AIWorkNext": "Next step after AI output (multi-select)",
    "CodeMain": "Role in code creation",
    "ICorPM": "Individual or manager",
    "WorkSetting": "Work setting",
    "AITrust": "Trust in AI",
    "AIAvoid": "Reason to avoid AI",
    "AIToolSwitch": "Reason for switching tools",
    "AIUse": "Organisation AI policy",
    "AITry": "Organisation AI tooling",
    "OrgSize": "Organisation size",
    "sentiment_5": "AI sentiment (target)",
    "n_pain_points": "Pain points reported (count)",
}
MISSINGNESS_EXCLUDED = {
    C.ID_COL,
    "sentiment_label",
    C.TARGET_ORDINAL,
    C.TARGET_BINARY,
    "in_ai_branch",
    "answered_sentiment",
    "years_code_flagged",
    "work_exp_flagged",
    "org_size",
}
GROUP_OUTSIDE, GROUP_SKIPPED, GROUP_ANSWERED = (
    "Outside AI section",
    "In AI section,\nskipped sentiment",
    "Answered\nsentiment",
)

# Columns entering the association matrix, and how each is treated.
NUMERIC, CATEGORICAL = "numeric", "categorical"
ASSOCIATION_COLUMNS: dict[str, str] = {
    C.TARGET_ORDINAL: NUMERIC,
    "ai_daily": NUMERIC,
    "ai_complex": NUMERIC,
    "knowledge_source_ai": NUMERIC,
    "job_sat": NUMERIC,
    "age": NUMERIC,
    "years_code": NUMERIC,
    "work_exp": NUMERIC,
    "org_size": NUMERIC,
    "n_pain_points": NUMERIC,
    "AITrust": CATEGORICAL,
    "AIAvoid": CATEGORICAL,
    "AIUse": CATEGORICAL,
    "AITry": CATEGORICAL,
    "AIToolSwitch": CATEGORICAL,
    "Role": CATEGORICAL,
    "Country": CATEGORICAL,
    "Industry": CATEGORICAL,
    "CodeMain": CATEGORICAL,
    "Employment": CATEGORICAL,
    "ICorPM": CATEGORICAL,
    "WorkSetting": CATEGORICAL,
}


# ---------------------------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------------------------
def rate_table(
    groups: pd.Series, outcome: pd.Series, *, order: Sequence[str] | None = None, min_n: int = MIN_GROUP_N
) -> pd.DataFrame:
    """Rate of a 0/1 outcome per group with Wilson 95% intervals.

    Groups smaller than `min_n` are dropped rather than drawn with a meaningless interval. Without `order`
    the rows come back best-first, which is what the ranked dot plots need.

    Returns columns ``group, n, k, rate, lo, hi``.
    """
    frame = pd.DataFrame({"group": groups, "y": outcome}).dropna()
    counts = frame.groupby("group", observed=True)["y"].agg(n="size", k="sum")
    counts.index = counts.index.astype(object)
    counts = counts[counts["n"] >= min_n]
    if order is not None:
        counts = counts.reindex([g for g in order if g in counts.index])
    counts = counts.assign(rate=counts["k"] / counts["n"])
    if order is None:
        counts = counts.sort_values("rate", ascending=False)
    counts["lo"], counts["hi"] = viz.wilson_ci(counts["k"].to_numpy(), counts["n"].to_numpy())
    counts[["n", "k"]] = counts[["n", "k"]].astype(int)
    return counts.rename_axis("group").reset_index()


def newcombe_difference(k1: int, n1: int, k0: int, n0: int, z: float = 1.96) -> tuple[float, float, float]:
    """Difference of two proportions (group 1 minus group 0) with Newcombe's hybrid-score interval.

    Preferred over the textbook Wald interval because it reuses the Wilson bounds, so it stays inside [-1, 1]
    and keeps its coverage when one group is small or a rate is near the boundary.

    Returns ``(difference, lower, upper)``.
    """
    p1, p0 = k1 / n1, k0 / n0
    lo1, hi1 = (float(v) for v in viz.wilson_ci(k1, n1, z))
    lo0, hi0 = (float(v) for v in viz.wilson_ci(k0, n0, z))
    diff = p1 - p0
    return diff, diff - float(np.hypot(p1 - lo1, hi0 - p0)), diff + float(np.hypot(hi1 - p1, p0 - lo0))


def bin_values(values: pd.Series, edges: Sequence[float], labels: Sequence[str]) -> pd.Series:
    """Bin a numeric column into labelled, left-closed intervals ``[edge_i, edge_i+1)``.

    Left-closed so that "5" lands in "5-9" and not in "<5"; values outside the outer edges become NaN
    instead of silently falling into an end bin.
    """
    if len(labels) != len(edges) - 1:
        raise ValueError("need exactly one label per interval")
    return pd.cut(values, bins=list(edges), labels=list(labels), right=False)


def cramers_v(x: pd.Series, y: pd.Series, *, bias_correction: bool = True) -> float:
    """Cramer's V between two categorical series (0 = independent, 1 = one determines the other).

    The plain statistic is biased upward when tables are large relative to the sample, which would make
    many-level columns such as Country look spuriously associated with everything. The Bergsma (2013)
    correction removes the expected bias; the result is clipped at zero.
    """
    table = pd.crosstab(x, y)
    n_rows, n_cols = table.shape
    n = table.to_numpy().sum()
    if min(n_rows, n_cols) < 2 or n < 2:
        return float("nan")
    phi2 = stats.chi2_contingency(table, correction=False)[0] / n
    if not bias_correction:
        return float(np.sqrt(phi2 / (min(n_rows, n_cols) - 1)))
    phi2 = max(0.0, phi2 - (n_rows - 1) * (n_cols - 1) / (n - 1))
    rows_adj = n_rows - (n_rows - 1) ** 2 / (n - 1)
    cols_adj = n_cols - (n_cols - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2 / max(min(rows_adj, cols_adj) - 1, 1e-12)))


def correlation_ratio(categories: pd.Series, values: pd.Series) -> float:
    """Correlation ratio eta: share of a numeric column's variance a categorical one explains (square root).

    The categorical-vs-numeric counterpart of Cramer's V; it ranges from 0 (group means equal) to 1 (values
    are constant within each group).
    """
    frame = pd.DataFrame({"g": categories, "v": values}).dropna()
    total = ((frame["v"] - frame["v"].mean()) ** 2).sum()
    if total == 0:
        return float("nan")
    group_means = frame.groupby("g")["v"].transform("mean")
    explained = ((group_means - frame["v"].mean()) ** 2).sum()
    return float(np.sqrt(explained / total))


def association(a: pd.Series, b: pd.Series, kind_a: str, kind_b: str) -> float:
    """Strength (0-1) of the association between two columns, choosing the measure from their types."""
    joint = pd.concat([a, b], axis=1).dropna()
    if len(joint) < MIN_PAIR_N:
        return float("nan")
    first, second = joint.iloc[:, 0], joint.iloc[:, 1]
    if kind_a == kind_b == CATEGORICAL:
        return cramers_v(first, second)
    if kind_a == kind_b == NUMERIC:
        return float(abs(stats.spearmanr(first, second)[0]))
    categories, numbers = (first, second) if kind_a == CATEGORICAL else (second, first)
    return correlation_ratio(categories, numbers)


def association_matrix(df: pd.DataFrame, columns: dict[str, str]) -> pd.DataFrame:
    """Symmetric matrix of pairwise association strengths with 1 on the diagonal.

    Each pair uses the rows where both columns are answered, so the AI-section questions are compared only
    among people who saw them.
    """
    names = list(columns)
    matrix = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            value = association(df[first], df[second], columns[first], columns[second])
            matrix.loc[first, second] = matrix.loc[second, first] = value
    return matrix


def spearman_with_ci(
    x: pd.Series, y: pd.Series, *, n_boot: int = N_BOOT, seed: int = C.SEED
) -> tuple[float, float, float, int]:
    """Spearman rho with a percentile-bootstrap 95% interval (resampling respondents), plus the sample size.

    Returns ``(rho, lower, upper, n)``.
    """
    joint = pd.concat([x, y], axis=1).dropna().to_numpy()
    n = len(joint)
    rng = np.random.default_rng(seed)
    draws = [stats.spearmanr(*joint[rng.integers(0, n, n)].T)[0] for _ in range(n_boot)]
    lo, hi = np.quantile(draws, [ALPHA / 2, 1 - ALPHA / 2])
    return float(stats.spearmanr(*joint.T)[0]), float(lo), float(hi), n


def selection_bounds(favorable_among_answerers: float, answered_share: float) -> dict[str, float]:
    """Favorable share among *everyone* who reached the AI section, under three assumptions on non-answerers.

    Manski-style bounds: if no non-answerer would have been favorable the share is ``p * q``; if all would
    have been it is ``p * q + (1 - q)``; "missing at random" gives ``p`` itself. The width of the bracket is
    the price of selection, which no sample size can shrink.
    """
    lower = favorable_among_answerers * answered_share
    return {
        "lower": lower,
        "if_missing_at_random": favorable_among_answerers,
        "upper": lower + (1 - answered_share),
    }


# ---------------------------------------------------------------------------------------------
# Tables (all numbers come from here; the figure functions only draw)
# ---------------------------------------------------------------------------------------------
@dataclass
class Tables:
    """Every table the figures and the artifact need, computed once from the training and clean frames."""

    train: pd.DataFrame
    clean: pd.DataFrame
    overall: float
    overall_ci: tuple[float, float]
    rates: dict[str, pd.DataFrame]
    funnel: pd.DataFrame
    answer_rates: dict[str, pd.DataFrame]
    missingness: pd.DataFrame
    pain_points: pd.DataFrame
    usage_trust: dict[str, pd.DataFrame]
    associations: pd.DataFrame


def _pretty(label: str) -> str:
    return COLUMN_LABELS.get(label, label)


def _wrap(text: str, width: int = LABEL_WRAP) -> str:
    return textwrap.fill(str(text), width=width)


def _add_derived_columns(train: pd.DataFrame) -> pd.DataFrame:
    """Add the count of reported pain points (NaN for people who never saw the question)."""
    atoms = [c for c in train.columns if c.startswith("Disruption__")]
    return train.assign(n_pain_points=train[atoms].sum(axis=1).where(train[atoms[0]].notna()))


def tool_combination(row: pd.Series) -> str | float:
    """Readable label of the AI tool types one respondent uses, e.g. 'Coding assistant + Chat tool'."""
    if row.isna().all():
        return np.nan
    used = [TOOL_LABELS.get(col.split("__", 1)[1], col) for col, hit in row.items() if hit == 1]
    return " + ".join(used) if used else np.nan


def _group_rates(train: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Favorable-rate tables for every grouping that appears in a figure."""
    y = train[C.TARGET_BINARY]
    tool_cols = sorted(c for c in train.columns if c.startswith("AISelect__"))
    combos = train[tool_cols].apply(tool_combination, axis=1)
    frequent = combos.value_counts().loc[lambda s: s >= MIN_COMBO_N].head(TOP_N_COMBOS).index
    roles = train["Role"].where(train["Role"] != "Other")
    countries = train["Country"].where(train["Country"] != "Other").replace(COUNTRY_SHORT)
    return {
        "age": rate_table(train["age"].map(AGE_LABELS), y, order=list(AGE_LABELS.values())),
        "role": rate_table(roles, y),
        "years_coding": rate_table(
            bin_values(train["years_code"], YEARS_CODE_EDGES, YEARS_CODE_LABELS), y, order=YEARS_CODE_LABELS
        ),
        "daily_ai_hours": rate_table(train["ai_daily"].map(AI_DAILY_LABELS), y, order=list(AI_DAILY_LABELS.values())),
        "trust": rate_table(train["AITrust"], y, order=TRUST_ORDER),
        "org_policy": rate_table(train["AIUse"], y),
        "org_tooling": rate_table(train["AITry"], y),
        "avoid_reason": rate_table(train["AIAvoid"], y),
        "country": rate_table(countries, y),
        "tool_combination": rate_table(combos.where(combos.isin(frequent)), y),
    }


def _funnel(clean: pd.DataFrame) -> pd.DataFrame:
    """Respondent counts at each step from the full survey down to a usable sentiment label."""
    steps = [
        ("All respondents", len(clean)),
        ("Reached the AI section", int(clean["in_ai_branch"].sum())),
        ("Answered the sentiment question", int(clean["answered_sentiment"].sum())),
        ("Usable label (not 'Not sure')", int(clean[C.TARGET_ORDINAL].notna().sum())),
    ]
    table = pd.DataFrame(steps, columns=["step", "n"])
    table["share_of_all"] = table["n"] / table["n"].iloc[0]
    table["share_of_previous"] = table["n"] / table["n"].shift(1).fillna(table["n"].iloc[0])
    return table


def _answer_rates(clean: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Who reaches the AI section, and who answers once there, by the two columns asked of everyone."""
    in_branch = clean[clean["in_ai_branch"] == 1]
    tables: dict[str, pd.DataFrame] = {}
    for column in ("CodeMain", "Employment"):
        reached = rate_table(clean[column], clean["in_ai_branch"])
        answered = rate_table(in_branch[column], in_branch["answered_sentiment"])
        tables[column] = reached.merge(answered, on="group", suffixes=("_reached", "_answered"))
    return tables


def _missingness(clean: pd.DataFrame) -> pd.DataFrame:
    """Share missing per column (multi-selects collapsed to one row) within three respondent groups."""
    representative: dict[str, str] = {}
    for column in clean.columns:
        if column in MISSINGNESS_EXCLUDED:
            continue
        family = column.split("__", 1)[0]
        if "__" in column:
            representative.setdefault(family, column)
        else:
            representative[column] = column
    group = np.select(
        [clean["answered_sentiment"] == 1, clean["in_ai_branch"] == 1],
        [GROUP_ANSWERED, GROUP_SKIPPED],
        default=GROUP_OUTSIDE,
    )
    missing = pd.DataFrame({label: clean[column].isna() for label, column in representative.items()})
    by_group = missing.groupby(group).mean().T
    by_group["All respondents"] = missing.mean()
    by_group = by_group.reindex(columns=[GROUP_OUTSIDE, GROUP_SKIPPED, GROUP_ANSWERED, "All respondents"])
    return by_group.sort_values("All respondents")


def pain_point_table(train: pd.DataFrame) -> pd.DataFrame:
    """Prevalence of each reported pain point and its association with favorability, Holm-corrected.

    Only people who saw the pain-point question are compared; "did not report it" means they answered the
    question and left that item unticked. Lift is the difference in favorable share (reported minus not).
    """
    rows = []
    for column in sorted(c for c in train.columns if c.startswith("Disruption__")):
        seen = train[train[column].notna() & train[C.TARGET_BINARY].notna()]
        hit = seen[seen[column] == 1][C.TARGET_BINARY]
        miss = seen[seen[column] == 0][C.TARGET_BINARY]
        diff, lo, hi = newcombe_difference(int(hit.sum()), len(hit), int(miss.sum()), len(miss))
        p_value = proportions_ztest([hit.sum(), miss.sum()], [len(hit), len(miss)])[1]
        prev_lo, prev_hi = viz.wilson_ci(len(hit), len(seen))
        rows.append(
            {
                "atom": column.split("__", 1)[1],
                "n_seen": len(seen),
                "n_reported": len(hit),
                "prevalence": len(hit) / len(seen),
                "prevalence_lo": float(prev_lo),
                "prevalence_hi": float(prev_hi),
                "rate_reported": hit.mean(),
                "rate_not_reported": miss.mean(),
                "lift": diff,
                "lift_lo": lo,
                "lift_hi": hi,
                "p_value": p_value,
            }
        )
    table = pd.DataFrame(rows)
    table["label"] = table["atom"].map(DISRUPTION_LABELS).fillna(table["atom"])
    table["p_holm"] = holm_adjust(table["p_value"].tolist())
    return table.sort_values("lift").reset_index(drop=True)


def _usage_trust_grid(train: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Counts, favorable counts and rates for every (daily AI hours, trust) cell."""
    frame = train.assign(hours=train["ai_daily"].map(AI_DAILY_LABELS), trust=train["AITrust"])
    frame = frame[frame["trust"].isin(TRUST_ORDER)].dropna(subset=["hours", C.TARGET_BINARY])
    n = frame.pivot_table(index="hours", columns="trust", values=C.TARGET_BINARY, aggfunc="size", fill_value=0)
    k = frame.pivot_table(index="hours", columns="trust", values=C.TARGET_BINARY, aggfunc="sum", fill_value=0)
    n = n.reindex(index=list(AI_DAILY_LABELS.values()), columns=TRUST_ORDER, fill_value=0)
    k = k.reindex(index=n.index, columns=n.columns, fill_value=0)
    return {"n": n, "rate": (k / n.where(n > 0))}


def build_tables(train: pd.DataFrame, clean: pd.DataFrame) -> Tables:
    """Run every statistic once so figures and the artifact read from the same numbers."""
    train = _add_derived_columns(train)
    favorable = train[C.TARGET_BINARY]
    ci_lo, ci_hi = viz.wilson_ci(int(favorable.sum()), len(favorable))
    return Tables(
        train=train,
        clean=clean,
        overall=float(favorable.mean()),
        overall_ci=(float(ci_lo), float(ci_hi)),
        rates=_group_rates(train),
        funnel=_funnel(clean),
        answer_rates=_answer_rates(clean),
        missingness=_missingness(clean),
        pain_points=pain_point_table(train),
        usage_trust=_usage_trust_grid(train),
        associations=association_matrix(train, ASSOCIATION_COLUMNS),
    )


# ---------------------------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------------------------
def _sequential_cmap(color: str) -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list("seq", ["#ffffff", color])


def _percent_axis(ax: plt.Axes, *, vertical: bool, upper: float) -> None:
    """Fixed 0-100% ticks (bars must start at zero) with room above the interval for value labels."""
    ticks = np.arange(0, min(upper, 1.0) + 1e-9, 0.2)
    if vertical:
        ax.set_ylim(0, upper)
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    else:
        ax.set_xlim(0, upper)
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))


def _rate_bars(
    ax: plt.Axes,
    table: pd.DataFrame,
    *,
    overall: float | None,
    horizontal: bool = False,
    color: str = BLUE,
    label_width: int = LABEL_WRAP,
) -> None:
    """Bars of a rate per group with Wilson whiskers, the value, and n in the tick label.

    Bars start at zero so their length is honest. `overall` draws a dashed reference line.
    """
    position = np.arange(len(table))
    err = np.vstack([table["rate"] - table["lo"], table["hi"] - table["rate"]])
    upper = min(1.12, float(table["hi"].max()) + 0.14)
    if horizontal:
        labels = [f"{_wrap(g, label_width)}  (n={n:,})" for g, n in zip(table["group"], table["n"], strict=True)]
        ax.barh(
            position,
            table["rate"],
            color=color,
            height=0.62,
            xerr=err,
            error_kw={"ecolor": INK, "elinewidth": 1.2, "capsize": 3},
        )
        for pos, rate, hi in zip(position, table["rate"], table["hi"], strict=True):
            ax.text(hi + 0.012, pos, viz.pct(rate), va="center", ha="left", fontsize=9, color=INK)
        ax.set_yticks(position, labels)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        _percent_axis(ax, vertical=False, upper=upper)
        if overall is not None:
            ax.axvline(overall, color=GREY, linestyle="--", linewidth=1.3)
    else:
        labels = [f"{g}\nn={n:,}" for g, n in zip(table["group"], table["n"], strict=True)]
        ax.bar(
            position,
            table["rate"],
            color=color,
            width=0.64,
            yerr=err,
            error_kw={"ecolor": INK, "elinewidth": 1.2, "capsize": 3},
        )
        for pos, rate, hi in zip(position, table["rate"], table["hi"], strict=True):
            ax.text(
                pos,
                hi + 0.012,
                viz.pct(rate),
                va="bottom",
                ha="center",
                fontsize=9,
                color=INK,
                zorder=5,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5, "alpha": 0.9},
            )
        ax.set_xticks(position, labels)
        ax.grid(axis="x", visible=False)
        _percent_axis(ax, vertical=True, upper=upper)
        if overall is not None:
            ax.axhline(overall, color=GREY, linestyle="--", linewidth=1.3, zorder=1)


def _dot_ci(
    ax: plt.Axes,
    table: pd.DataFrame,
    *,
    overall: float | None,
    color: str = BLUE,
    label_width: int = LABEL_WRAP,
    rate: str = "rate",
    lo: str = "lo",
    hi: str = "hi",
    n: str = "n",
) -> None:
    """Ranked dot plot: one row per group, dot at the rate, line for the Wilson interval, n in the label.

    Dots do not need a zero baseline, so the axis zooms to the data; that keeps 20+ rows readable.
    """
    position = np.arange(len(table))
    ax.hlines(position, table[lo], table[hi], color=color, linewidth=2.2, alpha=0.55)
    ax.scatter(table[rate], position, color=color, s=34, zorder=3)
    labels = [f"{_wrap(g, label_width)}  (n={count:,})" for g, count in zip(table["group"], table[n], strict=True)]
    ax.set_yticks(position, labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(max(0.0, float(table[lo].min()) - 0.04), min(1.0, float(table[hi].max()) + 0.04))
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    if overall is not None:
        ax.axvline(overall, color=GREY, linestyle="--", linewidth=1.3)


def _annotated_heatmap(
    ax: plt.Axes,
    values: np.ndarray,
    text: list[list[str]],
    cmap,
    norm=None,
    *,
    dark_above: float | None = None,
    fontsize: float = 8.5,
    vmin=None,
    vmax=None,
):
    """imshow with a text label in every cell; labels turn white on dark cells so they stay readable."""
    image = ax.imshow(values, cmap=cmap, norm=norm, vmin=vmin, vmax=vmax, aspect="auto")
    ax.grid(False)
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]
            dark = dark_above is not None and np.isfinite(value) and value > dark_above
            ax.text(
                col,
                row,
                text[row][col],
                ha="center",
                va="center",
                fontsize=fontsize,
                color="white" if dark else INK,
            )
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0)
    return image


def _bracket(ax: plt.Axes, start: float, stop: float, height: float, text: str) -> None:
    """Horizontal bracket over a span of bars with a label, used to name groups of sentiment levels."""
    ax.plot(
        [start, start, stop, stop],
        [height - 0.012, height, height, height - 0.012],
        color=MUTED,
        linewidth=1.2,
        clip_on=False,
        transform=ax.get_xaxis_transform(),
    )
    ax.text(
        (start + stop) / 2,
        height + 0.01,
        text,
        ha="center",
        va="bottom",
        fontsize=9.5,
        color=INK,
        transform=ax.get_xaxis_transform(),
    )


def _headline(fig: Figure, text: str, width: int = 95) -> None:
    """Left-aligned, wrapped figure title that states the finding."""
    fig.suptitle(textwrap.fill(text, width), x=0.0, ha="left", fontsize=13, fontweight="bold")


def _wrap_title(ax: plt.Axes, width: int = 78) -> None:
    """Break a long axes title over lines (matplotlib's wrapping ignores the figure edge)."""
    ax.set_title(textwrap.fill(ax.get_title(loc="left"), width), loc="left")


def _trend_word(first: float, last: float) -> str:
    if abs(last - first) < FLAT_TREND:
        return "stays flat"
    return "rises" if last > first else "falls"


def ai_item_skip_median(missingness: pd.DataFrame) -> float:
    """Median share of sentiment answerers who left an AI-section question blank.

    AI-section questions are recognised by being blank for nearly everyone outside the section; this is the
    item-level skipping that the structural 'never shown' share must not be confused with.
    """
    in_section = missingness[missingness[GROUP_OUTSIDE] >= STRUCTURAL_SHARE]
    return float(in_section[GROUP_ANSWERED].median())


def strongest_usage_lift(rate: pd.DataFrame, counts: pd.DataFrame, min_n: int = MIN_CELL_N) -> tuple[str, float]:
    """Column (trust level) where going from lightest to heaviest usable AI use raises favorability most.

    Only cells with at least ``min_n`` respondents count, so a tiny cell cannot manufacture the headline.
    """
    best_column, best_lift = "", float("-inf")
    for column in rate.columns:
        usable = rate[column].where(counts[column] >= min_n).dropna()
        if len(usable) < 2:
            continue
        lift = float(usable.iloc[-1] - usable.iloc[0])
        if lift > best_lift:
            best_column, best_lift = str(column), lift
    return best_column, best_lift


def _n_note(n: int, *, whiskers: bool = True) -> str:
    """Standard figure subtitle: which sample, how big, and what the whiskers mean."""
    note = f"Training split, n={n:,} respondents with a usable sentiment answer."
    return f"{note} Whiskers: 95% Wilson interval." if whiskers else note


def _first_last(table: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    return table.iloc[0], table.iloc[-1]


# ---------------------------------------------------------------------------------------------
# Figures (one function each; each returns the written path)
# ---------------------------------------------------------------------------------------------
def fig_sentiment_distribution(t: Tables) -> str:
    """01: how the five answers split, with the favorable/neutral/unfavorable groupings bracketed."""
    counts = t.train[C.TARGET_ORDINAL].value_counts().reindex(range(1, 6)).astype(int)
    total = int(counts.sum())
    fig, ax = plt.subplots(figsize=(8.6, 5.4), layout="constrained")
    ax.bar(range(5), counts, color=SENTIMENT_COLORS, width=0.72)
    for idx, count in enumerate(counts):
        ax.text(
            idx,
            count + total * 0.006,
            f"{count:,}\n{viz.pct(count / total, 1)}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_xticks(range(5), [_wrap(label, 12) for label in C.SENTIMENT_ORDER])
    ax.set_ylim(0, counts.max() * 1.32)
    ax.set_ylabel("Respondents")
    ax.grid(axis="x", visible=False)
    for (start, stop), key, name in [
        ((-0.3, 1.3), (1, 2), "Unfavorable"),
        ((1.7, 2.3), (3, 3), "Neutral"),
        ((2.7, 4.3), (4, 5), "Favorable"),
    ]:
        share = counts.loc[key[0] : key[1]].sum() / total
        _bracket(ax, start, stop, 0.9, f"{name}: {viz.pct(share, 1)}")
    ci_lo, ci_hi = t.overall_ci
    ax.set_title(
        f"{'Most' if t.overall > 0.5 else 'Few'} answerers are favorable: "
        f"{viz.pct(t.overall)} chose a favorable option "
        f"(95% CI {viz.pct(ci_lo)}-{viz.pct(ci_hi)})",
        pad=22,
    )
    return viz.save(fig, "fig_eda_01_sentiment_distribution", subtitle=_n_note(total, whiskers=False))


def fig_survey_funnel(t: Tables) -> str:
    """02: the funnel from all respondents to a usable label, and who drops out at the first two steps."""
    fig = plt.figure(figsize=(14.5, 6.6), layout="constrained")
    grid = fig.add_gridspec(1, 3, width_ratios=[1.15, 1, 1])
    ax_funnel = fig.add_subplot(grid[0])
    funnel = t.funnel
    position = np.arange(len(funnel))
    ax_funnel.barh(position, funnel["n"], color=[GREY, TEAL, BLUE, PURPLE], height=0.6)
    for pos, row in funnel.iterrows():
        note = f"{row['n']:,}  ({viz.pct(row['share_of_all'], 1)} of all)"
        ax_funnel.text(row["n"] + funnel["n"].max() * 0.015, pos, note, va="center", fontsize=9.5)
    ax_funnel.set_yticks(position, [_wrap(s, 22) for s in funnel["step"]])
    ax_funnel.invert_yaxis()
    ax_funnel.set_xlim(0, funnel["n"].max() * 1.6)
    ax_funnel.set_xlabel("Respondents")
    ax_funnel.grid(axis="y", visible=False)
    ax_funnel.set_title("Respondents remaining at each step")

    stacked = pd.concat(
        [
            t.answer_rates["CodeMain"].assign(block="What they do with code"),
            t.answer_rates["Employment"].assign(block="Employment"),
        ],
        ignore_index=True,
    )
    # One header row per block, so block names sit in the label column instead of floating over the plots.
    n_first = int((stacked["block"] == stacked["block"].iloc[0]).sum())
    is_second = (stacked["block"] != stacked["block"].iloc[0]).to_numpy()
    stacked["row"] = np.arange(len(stacked)) + 1 + is_second
    header_rows = {stacked["block"].iloc[0]: 0, stacked["block"].iloc[-1]: n_first + 1}
    for slot, (suffix, title, color) in enumerate(
        [
            ("reached", "Reached the AI section", TEAL),
            ("answered", "Answered sentiment, given reached", BLUE),
        ]
    ):
        ax = fig.add_subplot(grid[slot + 1])
        ax.hlines(
            stacked["row"],
            stacked[f"lo_{suffix}"],
            stacked[f"hi_{suffix}"],
            color=color,
            linewidth=2.2,
            alpha=0.55,
        )
        ax.scatter(stacked[f"rate_{suffix}"], stacked["row"], color=color, s=34, zorder=3)
        ticks = list(stacked["row"]) + list(header_rows.values())
        names = [_wrap(g, 30) for g in stacked["group"]] + list(header_rows)
        ax.set_yticks(ticks, names if slot == 0 else [""] * len(ticks))
        if slot == 0:
            for label in ax.get_yticklabels()[-len(header_rows) :]:
                label.set_fontweight("bold")
                label.set_color(INK)
        ax.tick_params(left=False)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_xlabel(f"Share (95% CI); dashed: overall {viz.pct(funnel['share_of_previous'].iloc[1 + slot])}")
        ax.set_title(title)
        reference = funnel["share_of_previous"].iloc[1 + slot]
        ax.axvline(reference, color=GREY, linestyle="--", linewidth=1.3)
    low, high = funnel["share_of_all"].iloc[2], funnel["share_of_all"].iloc[3]
    _headline(
        fig,
        f"Only {viz.pct(low, 1)} of all respondents answered the sentiment question "
        f"({viz.pct(high, 1)} give a usable label), and who gets there depends on what they do",
    )
    return viz.save(
        fig,
        "fig_eda_02_survey_funnel",
        subtitle="Full cleaned table (30,903 rows). Counts do not use the sentiment value.",
    )


def fig_missingness_map(t: Tables) -> str:
    """03: share missing per column in three respondent groups, separating structural from item missing."""
    table = t.missingness
    fig, ax = plt.subplots(figsize=(9.4, 10.2), layout="constrained")
    values = table.to_numpy()
    text = [[viz.pct(v) for v in row] for row in values]
    image = _annotated_heatmap(ax, values, text, _sequential_cmap(TEAL), dark_above=0.6, vmin=0, vmax=1)
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(table.shape[0]), [_pretty(c) for c in table.index])
    ax.xaxis.tick_top()
    fig.colorbar(
        image,
        ax=ax,
        shrink=0.5,
        pad=0.02,
        format=PercentFormatter(1.0, decimals=0),
        label="Share of the group with the column missing",
    )
    outside = float(t.clean["in_ai_branch"].eq(0).mean())
    skipped = ai_item_skip_median(table)
    _headline(
        fig,
        f"Most missingness is structural: AI questions are blank by design for {viz.pct(outside)} of "
        f"respondents; among those who answered sentiment, the typical AI question is skipped by "
        f"{viz.pct(skipped)}",
        width=70,
    )
    return viz.save(
        fig,
        "fig_eda_03_missingness_map",
        subtitle="100% = never shown the question (structural); partial = reached it and skipped (item)",
    )


def _rate_by_ordered_axis(
    t: Tables,
    key: str,
    *,
    filename: str,
    xlabel: str,
    noun: str,
    subtitle: str,
    size: tuple[float, float] = (9.0, 5.6),
) -> str:
    """Shared body of the ordered-bin figures (age, coding years): bars plus a first-to-last headline."""
    table = t.rates[key]
    first, last = _first_last(table)
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    _rate_bars(ax, table, overall=t.overall)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"Favorable share (dashed: overall {viz.pct(t.overall)})")
    ax.set_title(
        f"Favorable share {_trend_word(first['rate'], last['rate'])} with {noun}: "
        f"{viz.pct(first['rate'])} ({first['group']}) to {viz.pct(last['rate'])} ({last['group']})"
    )
    return viz.save(fig, filename, subtitle=subtitle)


def fig_age(t: Tables) -> str:
    """04: favorable share by age bucket."""
    return _rate_by_ordered_axis(
        t,
        "age",
        filename="fig_eda_04_age",
        xlabel="Age bucket (years)",
        noun="age",
        subtitle=_n_note(len(t.train)),
    )


def fig_role(t: Tables) -> str:
    """05: favorable share by developer role (the 'Other' bucket is omitted because it has no meaning)."""
    table = t.rates["role"]
    fig, ax = plt.subplots(figsize=(9.4, 6.0), layout="constrained")
    _dot_ci(ax, table, overall=t.overall, label_width=36)
    ax.set_xlabel(f"Favorable share (dashed: overall {viz.pct(t.overall)})")
    top, bottom = table.iloc[0], table.iloc[-1]
    ax.set_title(
        f"Favorable share differs by role by {100 * (top['rate'] - bottom['rate']):.0f} points: "
        f"{viz.pct(top['rate'])} ({top['group']}) to {viz.pct(bottom['rate'])} ({bottom['group']})"
    )
    _wrap_title(ax, width=70)
    return viz.save(fig, "fig_eda_05_role", subtitle=_n_note(len(t.train)))


def fig_years_coding(t: Tables) -> str:
    """06: favorable share by years of coding experience."""
    return _rate_by_ordered_axis(
        t,
        "years_coding",
        filename="fig_eda_06_years_coding",
        xlabel="Years of coding experience",
        noun="coding experience",
        subtitle=_n_note(len(t.train)),
        size=(8.2, 5.4),
    )


def fig_daily_ai_hours(t: Tables, gradient: dict) -> str:
    """07: favorable share by hours of AI use per day, with the rank correlation as the headline number."""
    table = t.rates["daily_ai_hours"]
    reliable = table[table["n"] >= MIN_RANKED_N]  # the 'None' bucket is too small to headline
    first, last = reliable.iloc[0], reliable.iloc[-1]
    fig, ax = plt.subplots(figsize=(9.6, 5.8), layout="constrained")
    _rate_bars(ax, table, overall=t.overall)
    ax.set_xlabel("AI use per working day")
    ax.set_ylabel(f"Favorable share (dashed: overall {viz.pct(t.overall)})")
    rho = gradient["spearman_daily_hours_vs_sentiment"]
    ax.set_title(
        f"Favorable share {_trend_word(first['rate'], last['rate'])} with daily AI use: {viz.pct(first['rate'])} at "
        f"'{first['group'].replace(chr(10), ' ')}' to {viz.pct(last['rate'])} at "
        f"'{last['group'].replace(chr(10), ' ')}' "
        f"(Spearman rho {rho['rho']:.2f})"
    )
    _wrap_title(ax)
    return viz.save(fig, "fig_eda_07_daily_ai_hours", subtitle=_n_note(int(table["n"].sum())))


def fig_trust(t: Tables) -> str:
    """08: favorable share by the respondent's stated trust level, ordered from distrust to trust."""
    table = t.rates["trust"]
    fig, ax = plt.subplots(figsize=(10.0, 5.2), layout="constrained")
    _rate_bars(ax, table, overall=t.overall, horizontal=True, label_width=44)
    ax.set_xlabel(f"Favorable share (dashed: overall {viz.pct(t.overall)})")
    first, last = _first_last(table)
    ax.set_title(
        f"Trust and sentiment move together: {viz.pct(first['rate'])} favorable among the distrustful "
        f"vs {viz.pct(last['rate'])} among the most trusting"
    )
    _wrap_title(ax)
    return viz.save(fig, "fig_eda_08_trust", subtitle=_n_note(int(table["n"].sum())))


def fig_org_policy(t: Tables) -> str:
    """09: favorable share by what the organisation says (AIUse) and does (AITry) about AI."""
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6), layout="constrained")
    for ax, key, title in [
        (axes[0], "org_policy", "Organisation's stance on AI use"),
        (axes[1], "org_tooling", "How the organisation selects AI tools"),
    ]:
        _dot_ci(ax, t.rates[key], overall=t.overall, label_width=42)
        ax.set_title(title)
        ax.set_xlabel(f"Favorable share (dashed: overall {viz.pct(t.overall)})")
    spread = max(t.rates[k]["rate"].max() - t.rates[k]["rate"].min() for k in ("org_policy", "org_tooling"))
    _headline(
        fig,
        "Organisational AI policy separates sentiment by up to "
        f"{100 * spread:.0f} percentage points, and organisations not using AI sit lowest",
        width=140,
    )
    return viz.save(fig, "fig_eda_09_org_policy", subtitle=_n_note(len(t.train)))


def fig_pain_points(t: Tables) -> str:
    """10: how common each pain point is, and how favorability differs between reporters and non-reporters."""
    table = t.pain_points
    position = np.arange(len(table))
    fig, (ax_prev, ax_lift) = plt.subplots(1, 2, figsize=(14.5, 6.0), layout="constrained", sharey=True)
    ax_prev.barh(
        position,
        table["prevalence"],
        color=TEAL,
        height=0.62,
        xerr=np.vstack([table["prevalence"] - table["prevalence_lo"], table["prevalence_hi"] - table["prevalence"]]),
        error_kw={"ecolor": INK, "elinewidth": 1.2, "capsize": 3},
    )
    for pos, value, hi in zip(position, table["prevalence"], table["prevalence_hi"], strict=True):
        ax_prev.text(hi + 0.01, pos, viz.pct(value), va="center", fontsize=9)
    ax_prev.set_yticks(
        position,
        [f"{label}  (n={n:,})" for label, n in zip(table["label"], table["n_reported"], strict=True)],
    )
    ax_prev.invert_yaxis()
    ax_prev.set_xlim(0, 0.85)
    ax_prev.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_prev.set_xlabel("Share of respondents reporting it (n in brackets)")
    ax_prev.set_title("How common")
    ax_prev.grid(axis="y", visible=False)

    significant = table["p_holm"] < ALPHA
    colors = np.where(table["lift"] < 0, ORANGE, BLUE)
    ax_lift.hlines(position, table["lift_lo"], table["lift_hi"], color=colors, linewidth=2.2, alpha=0.6)
    ax_lift.scatter(table["lift"][significant], position[significant], color=colors[significant], s=48, zorder=3)
    ax_lift.scatter(
        table["lift"][~significant],
        position[~significant],
        facecolors="white",
        edgecolors=colors[~significant],
        s=48,
        linewidths=1.6,
        zorder=3,
    )
    ax_lift.axvline(0, color=INK, linewidth=1.0)
    ax_lift.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:.0f}"))
    ax_lift.set_xlabel(
        "Favorable share, reporters minus non-reporters (percentage points)\n"
        "95% Newcombe interval; filled dot: significant after Holm correction, hollow: not"
    )
    ax_lift.set_title("Difference in favorable share")
    ax_lift.grid(axis="y", visible=False)
    if (table["lift"] < 0).all():
        verdict = (
            f"Every pain point goes with lower favorability, by {100 * -table['lift'].max():.0f} to "
            f"{100 * -table['lift'].min():.0f} percentage points"
        )
    else:
        verdict = "Pain points do not all point the same way"
    _headline(fig, verdict, width=115)
    return viz.save(fig, "fig_eda_10_pain_points", subtitle=_n_note(int(table["n_seen"].max()), whiskers=False))


def fig_avoid_reason(t: Tables) -> str:
    """11: favorable share by the main reason a respondent gives for avoiding AI."""
    table = t.rates["avoid_reason"]
    fig, ax = plt.subplots(figsize=(10.0, 5.0), layout="constrained")
    _rate_bars(ax, table, overall=t.overall, horizontal=True, label_width=46)
    ax.set_xlabel(f"Favorable share (dashed: overall {viz.pct(t.overall)})")
    top, bottom = table.iloc[0], table.iloc[-1]
    ax.set_title(
        f"Reasons to avoid AI split sentiment: {viz.pct(top['rate'])} favorable among those who avoid "
        f"nothing vs {viz.pct(bottom['rate'])} among '{bottom['group']}'"
    )
    _wrap_title(ax)
    return viz.save(fig, "fig_eda_11_avoid_reason", subtitle=_n_note(int(table["n"].sum())))


def fig_association_matrix(t: Tables) -> str:
    """12: mixed-type association matrix, ordered by association with the target."""
    matrix = t.associations
    others = matrix[C.TARGET_ORDINAL].drop(C.TARGET_ORDINAL).sort_values(ascending=False).index.tolist()
    order = [C.TARGET_ORDINAL, *others]
    matrix = matrix.loc[order, order]
    values = matrix.to_numpy().copy()
    values[np.triu_indices_from(values, k=1)] = np.nan
    text = [["" if np.isnan(v) else f"{v:.2f}" for v in row] for row in values]
    fig, ax = plt.subplots(figsize=(12.0, 10.0), layout="constrained")
    image = _annotated_heatmap(
        ax,
        np.ma.masked_invalid(values),
        text,
        _sequential_cmap(BLUE),
        dark_above=0.55,
        fontsize=7.5,
        vmin=0,
        vmax=1,
    )
    labels = [_pretty(c) + (" [cat]" if ASSOCIATION_COLUMNS[c] == CATEGORICAL else "") for c in order]
    ax.set_xticks(range(len(order)), labels, rotation=60, ha="right")
    ax.set_yticks(range(len(order)), labels)
    fig.colorbar(image, ax=ax, shrink=0.6, pad=0.02, label="Association strength (0 = none, 1 = perfect)")
    ranked = matrix[C.TARGET_ORDINAL].drop(C.TARGET_ORDINAL).sort_values(ascending=False)
    _headline(
        fig,
        f"Sentiment is most strongly linked to {_pretty(ranked.index[0])} ({ranked.iloc[0]:.2f}) and "
        f"{_pretty(ranked.index[1])} ({ranked.iloc[1]:.2f}); age is {ranked['age']:.2f}",
        width=80,
    )
    return viz.save(
        fig,
        "fig_eda_12_association_matrix",
        subtitle="Cramer's V (bias-corrected) for categorical pairs [cat], correlation ratio for mixed, "
        "|Spearman| for numeric. Pairwise-complete rows.",
    )


def fig_country(t: Tables) -> str:
    """13: favorable share by country (top 20 by respondent count)."""
    table = t.rates["country"]
    fig, ax = plt.subplots(figsize=(8.8, 8.2), layout="constrained")
    _dot_ci(ax, table, overall=t.overall)
    ax.set_xlabel(f"Favorable share (dashed: overall {viz.pct(t.overall)})")
    top, bottom = table.iloc[0], table.iloc[-1]
    clear = int(((table["lo"] > t.overall) | (table["hi"] < t.overall)).sum())
    ax.set_title(
        f"Countries span {viz.pct(bottom['rate'])} ({bottom['group']}) to {viz.pct(top['rate'])} "
        f"({top['group']}); {clear} of {len(table)} have intervals that exclude the overall "
        f"{viz.pct(t.overall)}"
    )
    _wrap_title(ax)
    return viz.save(
        fig,
        "fig_eda_13_country",
        subtitle=f"20 largest countries, training split, n={int(table['n'].sum()):,}. Whiskers: 95% CI.",
    )


def fig_usage_trust_heatmap(t: Tables) -> str:
    """14: favorable share per (daily AI hours, trust) cell with counts; cells under MIN_CELL_N are greyed."""
    counts, rate = t.usage_trust["n"], t.usage_trust["rate"]
    shown = rate.where(counts >= MIN_CELL_N)
    values = np.ma.masked_invalid(shown.to_numpy(dtype=float))
    low, high = float(np.nanmin(shown)), float(np.nanmax(shown))
    cmap = LinearSegmentedColormap.from_list("div", [ORANGE, "#f4f4f4", BLUE]).copy()
    cmap.set_bad("#eef0f3")
    norm = TwoSlopeNorm(vcenter=t.overall, vmin=min(low, t.overall - 0.01), vmax=max(high, t.overall + 0.01))
    text = [
        [
            (
                f"{viz.pct(rate.iloc[i, j])}\nn={counts.iloc[i, j]:,}"
                if counts.iloc[i, j] >= MIN_CELL_N
                else f"n={counts.iloc[i, j]:,}\n(<{MIN_CELL_N})"
            )
            for j in range(counts.shape[1])
        ]
        for i in range(counts.shape[0])
    ]
    fig, ax = plt.subplots(figsize=(11.5, 6.6), layout="constrained")
    image = _annotated_heatmap(ax, values, text, cmap, norm=norm, fontsize=9)
    ax.set_xticks(range(counts.shape[1]), [_wrap(c.replace("I trust it ", "Trust "), 26) for c in counts.columns])
    ax.set_yticks(range(counts.shape[0]), [h.replace("\n", " ") for h in counts.index])
    ax.set_xlabel("Stated trust in AI (distrust to trust)")
    ax.set_ylabel("AI use per working day")
    fig.colorbar(
        image,
        ax=ax,
        shrink=0.75,
        pad=0.02,
        format=PercentFormatter(1.0, decimals=0),
        label=f"Favorable share (centre = overall {viz.pct(t.overall)})",
    )
    lift_column, lift = strongest_usage_lift(rate, counts)
    _headline(
        fig,
        f"Trust and usage both move sentiment: favorable share runs from {viz.pct(low)} to {viz.pct(high)} "
        f"across cells, and heavier use lifts it most ({100 * lift:.0f} points) among '"
        f"{lift_column.replace('I trust it ', 'trust ')}'",
        width=100,
    )
    return viz.save(
        fig,
        "fig_eda_14_usage_trust_heatmap",
        subtitle=_n_note(int(counts.to_numpy().sum()), whiskers=False)
        + f" Cells under n={MIN_CELL_N} are not coloured.",
    )


def fig_job_satisfaction(t: Tables) -> str:
    """15: the full sentiment distribution by job-satisfaction band, not just the favorable share."""
    band = bin_values(t.train["job_sat"], JOB_SAT_EDGES, JOB_SAT_LABELS)
    frame = pd.DataFrame({"band": band, "sentiment": t.train[C.TARGET_ORDINAL]}).dropna()
    shares = pd.crosstab(frame["band"], frame["sentiment"], normalize="index").reindex(JOB_SAT_LABELS)
    sizes = frame["band"].value_counts().reindex(JOB_SAT_LABELS)
    fig, ax = plt.subplots(figsize=(10.4, 5.4), layout="constrained")
    left = np.zeros(len(shares))
    for level, color, name in zip(range(1, 6), SENTIMENT_COLORS, C.SENTIMENT_ORDER, strict=True):
        ax.barh(range(len(shares)), shares[level], left=left, color=color, height=0.66, label=name)
        for row, (value, start) in enumerate(zip(shares[level], left, strict=True)):
            if value >= SMALL_LABEL_SHARE:
                ax.text(
                    start + value / 2,
                    row,
                    viz.pct(value),
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if level in (1, 5) else INK,
                )
        left += shares[level].to_numpy()
    ax.set_yticks(range(len(shares)), [f"{label}  (n={n:,})" for label, n in zip(JOB_SAT_LABELS, sizes, strict=True)])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Share of respondents in the satisfaction band")
    ax.set_ylabel("Job satisfaction (0-10)")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.16), title="AI sentiment", title_fontsize=9.5)
    favorable = shares[4] + shares[5]
    ax.set_title(
        f"Favorable share {_trend_word(favorable.iloc[0], favorable.iloc[-1])} with job satisfaction: "
        f"{viz.pct(favorable.iloc[0])} "
        f"at satisfaction {JOB_SAT_LABELS[0]} vs {viz.pct(favorable.iloc[-1])} at {JOB_SAT_LABELS[-1]}"
    )
    _wrap_title(ax)
    return viz.save(fig, "fig_eda_15_job_satisfaction", subtitle=f"Training split, n={int(sizes.sum()):,}")


def fig_tool_combinations(t: Tables) -> str:
    """16: favorable share by the combination of AI tool types a respondent uses."""
    table = t.rates["tool_combination"]
    fig, ax = plt.subplots(figsize=(9.6, 5.8), layout="constrained")
    _dot_ci(ax, table, overall=t.overall, color=PURPLE, label_width=44)
    ax.set_xlabel(f"Favorable share (dashed: overall {viz.pct(t.overall)})")
    top, bottom = table.iloc[0], table.iloc[-1]
    ax.set_title(
        f"Favorable share depends on the tool mix: {viz.pct(top['rate'])} for '{top['group']}' vs "
        f"{viz.pct(bottom['rate'])} for '{bottom['group']}'"
    )
    _wrap_title(ax)
    return viz.save(
        fig,
        "fig_eda_16_tool_combinations",
        subtitle=f"The {len(table)} most common combinations (each n >= {MIN_COMBO_N}), training split",
    )


# ---------------------------------------------------------------------------------------------
# Artifact
# ---------------------------------------------------------------------------------------------
CAVEATS = [
    (
        "Every sentiment rate describes people who chose to answer; the selection bounds show how far the "
        "share among everyone who reached the AI section could differ."
    ),
    (
        "Observational survey data: associations are not causal effects, and reverse causation is plausible "
        "(favorable developers may use AI more, not the reverse)."
    ),
    "Strongest/weakest groups are extremes of many comparisons, so their rates are optimistic.",
    (
        "The association matrix mixes three measures that are not on a common scale; use it to rank, not to "
        "compare magnitudes across types."
    ),
    "Group sizes below 30 are not drawn; intervals for small groups remain wide.",
]


def _group_records(table: pd.DataFrame, dimension: str) -> list[dict]:
    return [
        {
            "dimension": dimension,
            "group": str(r.group).replace("\n", " "),
            "n": int(r.n),
            "favorable": round(float(r.rate), 4),
            "ci_lo": round(float(r.lo), 4),
            "ci_hi": round(float(r.hi), 4),
        }
        for r in table.itertuples()
    ]


def extreme_groups(rates: dict[str, pd.DataFrame], *, top: int = TOP_N_RANKED) -> dict[str, list[dict]]:
    """Strongest and weakest groups across all dimensions among groups with at least MIN_RANKED_N respondents.

    The extremes of many comparisons are optimistic (winner's curse), so the artifact says so in its caveats.
    """
    pooled = [rec for key, table in rates.items() for rec in _group_records(table[table["n"] >= MIN_RANKED_N], key)]
    ranked = sorted(pooled, key=lambda rec: rec["favorable"], reverse=True)
    return {"strongest": ranked[:top], "weakest": ranked[::-1][:top]}


def usage_gradient(t: Tables) -> dict:
    """Usage-vs-favorability numbers: rank correlation, heaviest-vs-lightest gap, gradient within trust."""
    train = t.train
    rho, lo, hi, n = spearman_with_ci(train["ai_daily"], train[C.TARGET_ORDINAL])
    table = t.rates["daily_ai_hours"]
    reliable = table[table["n"] >= MIN_RANKED_N]  # the tiny 'None' bucket would make the gap meaningless
    first, last = reliable.iloc[0], reliable.iloc[-1]
    diff, diff_lo, diff_hi = newcombe_difference(int(last["k"]), int(last["n"]), int(first["k"]), int(first["n"]))
    within = {}
    for level in TRUST_ORDER:
        subset = train[train["AITrust"] == level]
        if subset[["ai_daily", C.TARGET_BINARY]].dropna().shape[0] >= MIN_RANKED_N:
            r, r_lo, r_hi, r_n = spearman_with_ci(subset["ai_daily"], subset[C.TARGET_BINARY], n_boot=N_BOOT // 4)
            within[level] = {"rho": round(r, 3), "ci": [round(r_lo, 3), round(r_hi, 3)], "n": r_n}
    return {
        "spearman_daily_hours_vs_sentiment": {
            "rho": round(rho, 3),
            "ci": [round(lo, 3), round(hi, 3)],
            "n": n,
        },
        "favorable_by_daily_hours": _group_records(table, "daily_ai_hours"),
        "heaviest_minus_lightest": {
            "from": str(first["group"]).replace("\n", " "),
            "to": str(last["group"]),
            "difference": round(diff, 4),
            "ci": [round(diff_lo, 4), round(diff_hi, 4)],
        },
        "spearman_within_trust_level_vs_favorable": within,
    }


def ordinal_trends(t: Tables) -> dict[str, dict]:
    """Rank correlation of sentiment with each ordinal driver, with bootstrap intervals."""
    out = {}
    for column in ("age", "years_code", "job_sat", "ai_daily", "ai_complex"):
        rho, lo, hi, n = spearman_with_ci(t.train[column], t.train[C.TARGET_ORDINAL])
        out[column] = {"rho": round(rho, 3), "ci": [round(lo, 3), round(hi, 3)], "n": n}
    return out


def build_artifact(t: Tables) -> dict:
    """Assemble the plain-number summary the report reads."""
    funnel = t.funnel.set_index("step")["n"].to_dict()
    p_answerers = t.overall
    lo, hi = t.overall_ci
    answered_share = funnel["Usable label (not 'Not sure')"] / funnel["Reached the AI section"]
    bounds = selection_bounds(p_answerers, answered_share)
    trust_table = t.rates["trust"]
    return {
        "funnel": {k: int(v) for k, v in funnel.items()},
        "favorable_share_among_answerers": {
            "rate": round(p_answerers, 4),
            "ci": [round(lo, 4), round(hi, 4)],
            "n_train": len(t.train),
        },
        "favorable_share_among_everyone_who_reached_ai_section": {
            "usable_label_share_of_reached": round(answered_share, 4),
            **{k: round(v, 4) for k, v in bounds.items()},
            "note": "Bounds assume non-answerers are never (lower) or always (upper) favorable.",
        },
        "answer_rates": {
            key: [
                {
                    "group": r.group,
                    "n": int(r.n_reached),
                    "reached_ai_section": round(r.rate_reached, 4),
                    "answered_given_reached": round(r.rate_answered, 4),
                }
                for r in table.itertuples()
            ]
            for key, table in t.answer_rates.items()
        },
        "extreme_groups": extreme_groups(t.rates),
        "usage_gradient": usage_gradient(t),
        "ordinal_trends_vs_sentiment": ordinal_trends(t),
        "trust_gradient": _group_records(trust_table, "trust"),
        "pain_points": [
            {
                "pain_point": r.label,
                "prevalence": round(r.prevalence, 4),
                "lift": round(r.lift, 4),
                "lift_ci": [round(r.lift_lo, 4), round(r.lift_hi, 4)],
                "p_holm": float(f"{r.p_holm:.3g}"),
            }
            for r in t.pain_points.itertuples()
        ],
        "strongest_associations_with_target": {
            k: round(float(v), 3)
            for k, v in t.associations[C.TARGET_ORDINAL]
            .drop(C.TARGET_ORDINAL)
            .sort_values(ascending=False)
            .head(TOP_N_ASSOCIATIONS)
            .items()
        },
        "caveats": CAVEATS,
    }


def _jsonable(value):
    """Convert numpy scalars so json can serialise the artifact."""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"not serialisable: {type(value)}")


def run() -> dict:
    """Compute every table, draw all figures, write ``artifacts/eda.json`` and return the artifact."""
    train, clean = P.load_train(), P.load_clean()
    tables = build_tables(train, clean)
    artifact = build_artifact(tables)
    gradient = artifact["usage_gradient"]
    figures = [
        fig_sentiment_distribution(tables),
        fig_survey_funnel(tables),
        fig_missingness_map(tables),
        fig_age(tables),
        fig_role(tables),
        fig_years_coding(tables),
        fig_daily_ai_hours(tables, gradient),
        fig_trust(tables),
        fig_org_policy(tables),
        fig_pain_points(tables),
        fig_avoid_reason(tables),
        fig_association_matrix(tables),
        fig_country(tables),
        fig_usage_trust_heatmap(tables),
        fig_job_satisfaction(tables),
        fig_tool_combinations(tables),
    ]
    artifact["figures"] = [path.rsplit("/", 1)[-1].removesuffix(".png") for path in figures]
    C.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PATH.write_text(json.dumps(artifact, indent=2, default=_jsonable))
    return artifact


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, default=_jsonable))
