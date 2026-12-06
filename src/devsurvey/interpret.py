"""Model interpretation: what does the final model actually use, and in which direction?

Tools
-----
* **SHAP** (TreeExplainer): additive, per-respondent attributions in log-odds. Global importance is the mean absolute
  SHAP value; the beeswarm shows direction and spread; dependence plots show the shape of each effect.
* **Partial dependence + ICE**: the model's average (and individual) response as one feature moves, others held at
  their observed values. SHAP and PDP agreeing is a useful cross-check.
* **SHAP interaction values**: which pairs of features act together beyond their separate effects.

SHAP is computed on a sample of the *training* split, so interpretation never touches the sealed test set. Attributions
describe the *model*, not the world: they show what the model relies on, not what would change a person's opinion.
"""

from __future__ import annotations

import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from . import config as C
from . import features as F
from . import models as M
from . import pipeline as P
from . import viz
from .final import FINAL_MODEL

ARTIFACT = C.ARTIFACTS / "interpret.json"
SHAP_SAMPLE = 3000
INTERACTION_SAMPLE = 800
TOP_FEATURES = 20
ICE_LINES = 60

PRETTY = {
    "AITrust": "How much they trust AI output",
    "ai_complex": "Rating of AI on complex tasks",
    "AIAvoid": "Why they avoid AI",
    "AIToolSwitch": "Reason for switching tools",
    "knowledge_source_ai": "Importance of AI as a knowledge source",
    "ai_daily": "Daily hours using AI",
    "ai_freq_1": "Frequency: AI tool 1",
    "ai_freq_2": "Frequency: AI tool 2",
    "ai_freq_3": "Frequency: AI tool 3",
    "ai_freq_4": "Frequency: AI tool 4",
    "AIUse": "Organisation's AI policy",
    "AITry": "How the organisation picks AI tools",
    "age": "Age bracket",
    "years_code": "Years coding",
    "work_exp": "Years of work experience",
    "job_sat": "Job satisfaction",
    "org_size": "Organisation size",
    "Country": "Country",
    "Role": "Role",
    "Industry": "Industry",
    "WorkSetting": "Work setting",
    "Employment": "Employment",
    "CodeMain": "Role in coding",
    "ICorPM": "IC vs manager",
    "years_code_flagged": "Coding years flagged invalid",
    "work_exp_flagged": "Work years flagged invalid",
}
FAMILY_OF = {
    c: fam for fam, cols in {"context": [], "usage": [], "org_policy": [], "attitudes": []}.items() for c in cols
}


def pretty(column: str) -> str:
    """Readable name for a cleaned column, including the expanded multi-select atoms."""
    if column in PRETTY:
        return PRETTY[column]
    if "__" in column:
        group, atom = column.split("__", 1)
        prefix = {"AISelect": "Uses", "Disruption": "Pain point", "AIWorkNext": "Verifies by"}.get(group, group)
        return f"{prefix}: {atom.replace('_', ' ')}"
    return column


def booster_inputs(pipe, X: pd.DataFrame):
    """Return (model, design frame) in the exact form the underlying booster sees, whichever booster won."""
    pre, estimator = pipe.steps[0][1], pipe.steps[-1][1]
    design = pre.transform(X)
    if isinstance(estimator, M.LGBMCategorical):
        return estimator.model_, estimator._frame(design), design
    return estimator, design, design


def compute_shap(pipe, X: pd.DataFrame, n_interaction: int = 0):
    """SHAP values for the favorable class in log-odds, as an (n, features) array, plus the design frame."""
    model, frame, design = booster_inputs(pipe, X)
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(frame)
    if isinstance(values, list):  # older shap returns one array per class
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:  # (n, features, classes)
        values = values[:, :, 1]
    interactions = None
    if n_interaction:
        sub = frame.iloc[:n_interaction]
        raw = explainer.shap_interaction_values(sub)
        interactions = np.asarray(raw[1] if isinstance(raw, list) else raw)
        if interactions.ndim == 4:
            interactions = interactions[..., 1]
    return values, design, interactions


def feature_families(columns: list[str], df: pd.DataFrame) -> dict[str, str]:
    fam = F.family_columns(df)
    return {c: next((f for f, cols in fam.items() if c in cols), "other") for c in columns}


# ---------------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------------
FAMILY_COLOR = {
    "context": viz.GREY,
    "usage": viz.BLUE,
    "org_policy": viz.ORANGE,
    "attitudes": viz.PURPLE,
    "other": viz.TEAL,
}


def fig_shap_bar(values, columns, families) -> str:
    imp = pd.Series(np.abs(values).mean(axis=0), index=columns).sort_values().tail(TOP_FEATURES)
    fig, ax = plt.subplots(figsize=(8.6, 7))
    ax.barh([pretty(c) for c in imp.index], imp.values, color=[FAMILY_COLOR[families[c]] for c in imp.index])
    ax.set_xlabel("Mean |SHAP value| (average effect on the log-odds of favorable)")
    all_imp = pd.Series(np.abs(values).mean(axis=0), index=columns)
    family_share = all_imp.groupby(pd.Series(families)[columns].to_numpy()).sum() / all_imp.sum()
    top_family = family_share.idxmax()
    top3 = "; ".join(pretty(c) for c in all_imp.nlargest(3).index)
    ax.set_title(
        f"Top drivers: {top3}\nThe {top_family} family carries {family_share.max():.0%} of the model's total reliance",
        loc="left",
    )
    ax.grid(axis="y", visible=False)
    handles = [plt.Line2D([], [], marker="s", ls="", color=c, label=f) for f, c in FAMILY_COLOR.items() if f != "other"]
    ax.legend(handles=handles, loc="lower right", title="Feature family")
    return viz.save(fig, "fig_int_01_shap_importance", subtitle=f"TreeExplainer, {SHAP_SAMPLE:,} training respondents")


def fig_beeswarm(values, design: pd.DataFrame) -> str:
    plt.figure(figsize=(9, 7.6))
    shap.summary_plot(
        values, design, feature_names=[pretty(c) for c in design.columns], max_display=15, show=False, plot_size=None
    )
    ax = plt.gca()
    ax.set_title("Direction and spread of every feature's effect", loc="left", fontweight="bold")
    ax.set_xlabel("SHAP value (log-odds of favorable): right pushes towards favorable")
    return viz.save(
        plt.gcf(),
        "fig_int_02_shap_beeswarm",
        subtitle="Colour is the feature value (blue low, red high); categorical codes are arbitrary",
    )


def fig_dependence(values, design: pd.DataFrame, columns: list[str]) -> str:
    imp = pd.Series(np.abs(values).mean(axis=0), index=columns).sort_values(ascending=False)
    top = [c for c in imp.index if pd.api.types.is_numeric_dtype(design[c]) and design[c].nunique() > 1][:6]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, col in zip(axes.ravel(), top, strict=False):
        j = columns.index(col)
        x = design[col].to_numpy()
        ax.scatter(
            x
            + np.random.default_rng(C.SEED).normal(0, 0.04, len(x))
            * (np.ptp(x[np.isfinite(x)]) / 6 if np.isfinite(x).any() else 0),
            values[:, j],
            s=7,
            alpha=0.35,
            color=viz.BLUE,
        )
        bins = pd.cut(pd.Series(x), bins=8, duplicates="drop")
        trend = pd.Series(values[:, j]).groupby(bins, observed=True).mean()
        centres = [iv.mid for iv in trend.index]
        ax.plot(centres, trend.values, color=viz.RED, lw=2.4, marker="o", ms=5, label="average effect")
        ax.axhline(0, color=viz.GREY, lw=1)
        ax.set_xlabel(pretty(col))
        ax.set_ylabel("SHAP value")
        ax.set_title(pretty(col), fontsize=10.5)
    axes[0, 0].legend(loc="best")
    fig.suptitle("Shape of the strongest effects", x=0.0, ha="left", fontweight="bold", fontsize=12.5)
    fig.tight_layout()
    return viz.save(
        fig,
        "fig_int_03_shap_dependence",
        subtitle="Each dot is a respondent; the red line is the binned average effect",
    )


def pdp_ice(pipe, X: pd.DataFrame, column: str, grid: np.ndarray, rng: np.random.Generator):
    """Average and individual predictions as `column` is set to each grid value for every row."""
    averages, ice = [], []
    pick = rng.choice(len(X), size=min(ICE_LINES, len(X)), replace=False)
    for value in grid:
        shifted = X.copy()
        shifted[column] = value
        p = pipe.predict_proba(shifted)[:, 1]
        averages.append(p.mean())
        ice.append(p[pick])
    return np.array(averages), np.array(ice).T


def fig_pdp(pipe, X: pd.DataFrame, columns: list[str], values) -> str:
    imp = pd.Series(np.abs(values).mean(axis=0), index=columns)
    numeric = [
        c for c in imp.sort_values(ascending=False).index if pd.api.types.is_numeric_dtype(X[c]) and X[c].nunique() > 3
    ][:4]
    rng = np.random.default_rng(C.SEED)
    fig, axes = plt.subplots(1, len(numeric), figsize=(4.3 * len(numeric), 4.2), sharey=True)
    for ax, col in zip(np.atleast_1d(axes), numeric, strict=True):
        grid = np.unique(np.quantile(X[col].dropna(), np.linspace(0.02, 0.98, 14)))
        avg, ice = pdp_ice(pipe, X, col, grid, rng)
        for line in ice:
            ax.plot(grid, line, color=viz.GREY, alpha=0.25, lw=0.9)
        ax.plot(grid, avg, color=viz.BLUE, lw=3, label="average (PDP)")
        ax.set_xlabel(pretty(col))
    np.atleast_1d(axes)[0].set_ylabel("Predicted probability of favorable")
    np.atleast_1d(axes)[0].legend()
    fig.suptitle(
        "Partial dependence and individual conditional expectation (ICE)",
        x=0.0,
        ha="left",
        fontweight="bold",
        fontsize=12.5,
    )
    fig.tight_layout()
    return viz.save(
        fig,
        "fig_int_04_pdp_ice",
        subtitle="Grey lines are individual respondents; spread shows interactions the average hides",
    )


def fig_interactions(interactions: np.ndarray, columns: list[str]) -> str:
    strength = np.abs(interactions).mean(axis=0)
    np.fill_diagonal(strength, 0)
    order = np.argsort(strength.sum(axis=1))[::-1][:12]
    sub = strength[np.ix_(order, order)]
    fig, ax = plt.subplots(figsize=(9, 7.6))
    im = ax.imshow(sub, cmap="magma_r")
    labels = [pretty(columns[i]) for i in order]
    ax.set_xticks(range(len(order)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(order)), labels)
    ax.grid(False)
    ax.set_title("Which features act together? Mean |SHAP interaction|")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Interaction strength")
    return viz.save(
        fig,
        "fig_int_05_shap_interactions",
        subtitle=f"{INTERACTION_SAMPLE} training respondents; off-diagonal pairs only",
    )


def fig_local(values, design: pd.DataFrame, proba: np.ndarray, columns: list[str]) -> str:
    """Why did the model score two very different respondents the way it did? Top contributions for each."""
    hi, lo = int(np.argmax(proba)), int(np.argmin(proba))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    for ax, idx, title in (
        (axes[0], hi, "Highest predicted favorability"),
        (axes[1], lo, "Lowest predicted favorability"),
    ):
        contrib = pd.Series(values[idx], index=columns)
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index[:9])[::-1]
        ax.barh(
            [pretty(c) for c in top.index], top.values, color=[viz.BLUE if v > 0 else viz.ORANGE for v in top.values]
        )
        ax.axvline(0, color=viz.INK, lw=1)
        ax.set_title(f"{title}\npredicted probability {proba[idx]:.2f}", fontsize=11)
        ax.set_xlabel("SHAP contribution (log-odds)")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return viz.save(
        fig,
        "fig_int_06_local_explanations",
        subtitle="Blue pushes towards favorable, orange away; two real (anonymous) respondents",
    )


# ---------------------------------------------------------------------------------------------------------------------
def run() -> dict:
    """Compute SHAP and PDP on a training sample, write figures and ``interpret.json``."""
    # Trust note: joblib uses pickle, so never load a model file from an untrusted source. This file is written by
    # `final.run()` on this machine and is git-ignored, so it is only ever loaded by the code that produced it.
    # SHAP warns that LightGBM's binary output "has changed to a list of ndarray"; compute_shap already handles both.
    warnings.filterwarnings("ignore", message=".*binary classifier with TreeExplainer.*")
    bundle = joblib.load(FINAL_MODEL)
    pipe, cols = bundle["model"], bundle["cols"]
    train = P.load_train()
    sample = train.sample(min(SHAP_SAMPLE, len(train)), random_state=C.SEED).reset_index(drop=True)

    values, design, _ = compute_shap(pipe, sample[cols])
    columns = list(design.columns)
    _, _, interactions = compute_shap(pipe, sample[cols].iloc[:INTERACTION_SAMPLE], n_interaction=INTERACTION_SAMPLE)
    families = feature_families(columns, train)
    proba = pipe.predict_proba(sample[cols])[:, 1]

    fig_shap_bar(values, columns, families)
    fig_beeswarm(values, design)
    fig_dependence(values, design, columns)
    fig_pdp(pipe, sample[cols], columns, values)
    fig_interactions(interactions, columns)
    fig_local(values, design, proba, columns)

    importance = pd.Series(np.abs(values).mean(axis=0), index=columns).sort_values(ascending=False)
    by_family = importance.groupby(pd.Series(families)).sum()
    direction = {
        c: round(float(np.corrcoef(design[c].fillna(design[c].median()), values[:, columns.index(c)])[0, 1]), 3)
        for c in importance.index[:12]
        if design[c].nunique() > 2
    }
    result = {
        "top_features": {pretty(c): round(float(v), 4) for c, v in importance.head(15).items()},
        "family_share_of_mean_abs_shap": (by_family / by_family.sum()).round(4).to_dict(),
        "value_vs_shap_correlation_top12": {pretty(c): v for c, v in direction.items()},
        "shap_sample": len(sample),
        "caveats": [
            "SHAP explains the model, not causal effects.",
            "Categorical codes in the beeswarm colour scale are arbitrary.",
        ],
    }
    ARTIFACT.write_text(json.dumps(result, indent=2))
    return {"top5": list(result["top_features"].items())[:5], "family_share": result["family_share_of_mean_abs_shap"]}


if __name__ == "__main__":
    print(run())
