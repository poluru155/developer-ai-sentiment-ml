"""Model selection: which algorithm family and which feature layers explain developer sentiment?

All comparisons use the **training split only**, with the same 5x2 repeated stratified cross-validation folds for every
candidate. Using identical folds makes the comparison *paired*, so per-fold score differences isolate the model effect
from the luck of the split. Differences are tested with the Nadeau-Bengio corrected resampled t-test (plain t-tests
overstate significance because overlapping training sets make folds dependent) and adjusted with Holm's method.

Studies
-------
1. ``model_zoo``      binary target (favorable), 10 algorithms across 6 families.
2. ``ordinal``        5-level target: unordered multiclass versus ordinal (cumulative) formulations.
3. ``feature_sets``   nested layers (context, +usage, +org policy, +attitudes) and leave-one-family-out.
4. ``learning_curve`` train and validation score versus training-set size (bias/variance diagnosis).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold

from . import config as C
from . import evaluate as E
from . import features as F
from . import models as M
from . import pipeline as P
from . import viz

N_SPLITS, N_REPEATS = 5, 2
N_FOLDS = N_SPLITS * N_REPEATS
CV_JOBS = 3  # parallel folds; each model additionally uses N_JOBS threads
HEADLINE_SET = "+attitudes"
LEARNING_FRACTIONS = (0.10, 0.20, 0.35, 0.50, 0.75, 1.00)
ARTIFACT = C.ARTIFACTS / "compare.json"
PRACTICAL_MARGIN_AUC = 0.01  # one AUC point: smaller gaps are treated as practically equivalent, whatever their p-value
TABLES = C.ARTIFACTS / "compare_tables.joblib"  # all result tables, so figures can be re-rendered without recomputing


@dataclass(frozen=True)
class FoldResult:
    """Score of one model on one fold."""

    model: str
    fold: int
    metrics: dict[str, float]
    fit_seconds: float


# ---------------------------------------------------------------------------------------------------------------------
# Cross-validation engine
# ---------------------------------------------------------------------------------------------------------------------
def make_splits(df: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Identical repeated stratified folds for every model, stratified on the 5-level target."""
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=C.SEED)
    return list(cv.split(df, df[C.TARGET_ORDINAL].astype(int)))


def _fit_fold(spec: M.ModelSpec, df: pd.DataFrame, cols: list[str], fold: int, train_idx, val_idx, *, ordinal: bool):
    """Fit on a training fold, score on the validation fold. Returns (FoldResult, validation predictions)."""
    train, val = df.iloc[train_idx], df.iloc[val_idx]
    start = time.perf_counter()
    if ordinal:
        model = spec.build(train, cols).fit(train[cols], train[C.TARGET_ORDINAL].astype(int))
        proba = model.predict_proba(val[cols])
        metrics = E.ordinal_metrics(
            val[C.TARGET_ORDINAL].to_numpy(), proba, model.classes_ if hasattr(model, "classes_") else np.arange(1, 6)
        )
        # Collapse to the binary question as well, so ordinal models are comparable with the binary zoo.
        p_fav = proba[:, 3:].sum(axis=1)
        metrics["roc_auc_binary"] = float(roc_auc_score(val[C.TARGET_BINARY], p_fav))
        preds = proba
    else:
        model = spec.build(train, cols).fit(train[cols], train[C.TARGET_BINARY].astype(int))
        preds = model.predict_proba(val[cols])[:, 1]
        metrics = E.binary_metrics(val[C.TARGET_BINARY].to_numpy(), preds)
    seconds = time.perf_counter() - start
    return FoldResult(spec.name, fold, metrics, seconds), (val_idx, preds)


def cross_validate(specs: list[M.ModelSpec], df: pd.DataFrame, cols: list[str], splits, *, ordinal: bool = False):
    """Run every spec on every fold in parallel. Returns (fold table, out-of-fold predictions of repeat 0)."""
    jobs = [(s, f, tr, va) for s in specs for f, (tr, va) in enumerate(splits)]
    out = Parallel(n_jobs=CV_JOBS)(delayed(_fit_fold)(s, df, cols, f, tr, va, ordinal=ordinal) for s, f, tr, va in jobs)
    rows, oof = [], {s.name: np.full((len(df), 5) if ordinal else len(df), np.nan) for s in specs}
    for (result, (val_idx, preds)), (spec, fold, _, _) in zip(out, jobs, strict=True):
        rows.append({"model": result.model, "fold": result.fold, "fit_seconds": result.fit_seconds, **result.metrics})
        if fold < N_SPLITS:  # first repeat partitions the data: its validation predictions are a full out-of-fold set
            oof[spec.name][val_idx] = preds
    return pd.DataFrame(rows), oof


# ---------------------------------------------------------------------------------------------------------------------
# Summaries and tests
# ---------------------------------------------------------------------------------------------------------------------
def summarise(folds: pd.DataFrame, metric: str, n_train: int, n_val: int) -> pd.DataFrame:
    """Mean with a 95% CI that accounts for fold dependence (Nadeau-Bengio variance inflation)."""
    rows = []
    for model, g in folds.groupby("model"):
        k, mean, var = len(g), g[metric].mean(), g[metric].var(ddof=1)
        se = np.sqrt((1 / k + n_val / n_train) * var)
        half = stats.t.ppf(0.975, k - 1) * se
        rows.append({"model": model, "mean": mean, "lo": mean - half, "hi": mean + half, "sd_folds": np.sqrt(var)})
    return pd.DataFrame(rows).sort_values("mean", ascending=False).reset_index(drop=True)


def pairwise_tests(folds: pd.DataFrame, metric: str, n_train: int, n_val: int) -> pd.DataFrame:
    """All model pairs: mean difference, corrected-t p-value, Holm-adjusted p-value."""
    wide = folds.pivot(index="fold", columns="model", values=metric)
    pairs, raw = [], []
    names = list(wide.columns)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            diff = (wide[a] - wide[b]).to_numpy()
            _, p = E.corrected_resampled_ttest(diff, n_train, n_val)
            pairs.append((a, b, diff.mean()))
            raw.append(p)
    adjusted = E.holm_adjust(raw)
    return pd.DataFrame(
        [
            {"a": a, "b": b, "mean_diff": d, "p_raw": p, "p_holm": q}
            for (a, b, d), p, q in zip(pairs, raw, adjusted, strict=True)
        ]
    )


# ---------------------------------------------------------------------------------------------------------------------
# Studies
# ---------------------------------------------------------------------------------------------------------------------
def study_model_zoo(df, splits):
    cols = F.feature_set(HEADLINE_SET, df)
    folds, oof = cross_validate(M.ZOO, df, cols, splits)
    return folds, oof, cols


def study_ordinal(df, splits):
    cols = F.feature_set(HEADLINE_SET, df)
    return cross_validate(M.ORDINAL_ZOO, df, cols, splits, ordinal=True)


def study_feature_sets(df, splits):
    """Nested layers, then leave-one-family-out from the full set, both with LightGBM."""
    spec = M.ZOO_BY_NAME["LightGBM"]
    fam = F.family_columns(df)
    nested, loo = [], []
    for name in ("context", "+usage", "+org_policy", "+attitudes"):
        folds, _ = cross_validate([spec], df, F.feature_set(name, df), splits)
        nested.append(folds.assign(feature_set=name, n_features=len(F.feature_set(name, df))))
    full = F.feature_set(HEADLINE_SET, df)
    for family, cols in fam.items():
        keep = [c for c in full if c not in set(cols)]
        folds, _ = cross_validate([spec], df, keep, splits)
        loo.append(folds.assign(dropped=family))
    return pd.concat(nested), pd.concat(loo)


def study_learning_curve(df, splits):
    """Train and validation AUC as the training set grows, on 5 folds of repeat 0."""
    spec = M.ZOO_BY_NAME["LightGBM"]
    cols = F.feature_set(HEADLINE_SET, df)
    rng = np.random.default_rng(C.SEED)
    rows = []
    for fraction in LEARNING_FRACTIONS:
        for fold, (tr, va) in enumerate(splits[:N_SPLITS]):
            sub = rng.choice(tr, size=max(200, int(len(tr) * fraction)), replace=False)
            model = spec.build(df.iloc[sub], cols).fit(df.iloc[sub][cols], df.iloc[sub][C.TARGET_BINARY].astype(int))
            for part, idx in (("train", sub), ("validation", va)):
                p = model.predict_proba(df.iloc[idx][cols])[:, 1]
                rows.append(
                    {
                        "fraction": fraction,
                        "n": len(sub),
                        "fold": fold,
                        "part": part,
                        "roc_auc": roc_auc_score(df.iloc[idx][C.TARGET_BINARY], p),
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Figures (one small function each)
# ---------------------------------------------------------------------------------------------------------------------
FAMILY_COLORS = {
    "baseline": viz.GREY,
    "linear": viz.BLUE,
    "bagging": viz.GREEN,
    "boosting": viz.ORANGE,
    "neural": viz.PURPLE,
    "ensemble": viz.RED,
}


def _family_of(model: str) -> str:
    return next(s.family for s in M.ZOO if s.name == model)


def fig_auc_forest(summary: pd.DataFrame, n_models: int) -> str:
    """Forest plot of cross-validated AUC. The do-nothing baseline (AUC 0.5) is left out of the axis range so the
    differences between real models stay visible; it is stated in the footer instead."""
    s = summary[summary["model"] != "Prior (dummy)"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.2, 0.55 * len(s) + 1.8))
    for i, r in enumerate(s.itertuples()):
        colour = FAMILY_COLORS[_family_of(r.model)]
        ax.plot([r.lo, r.hi], [i, i], color=colour, lw=3, solid_capstyle="round")
        ax.scatter(r.mean, i, s=80, color=colour, zorder=3, edgecolor="white", linewidth=1.3)
        ax.text(r.hi + 0.0012, i, f"{r.mean:.3f}", va="center", fontsize=9.5, color=viz.INK)
    ax.set_yticks(range(len(s)), s["model"])
    ax.set_xlabel("Cross-validated ROC AUC (mean and 95% CI, corrected for fold dependence)")
    strong = s.sort_values("mean", ascending=False)
    spread = strong["mean"].iloc[0] - strong["mean"].iloc[min(4, len(strong) - 1)]
    ax.set_title(f"Five different algorithms land within {spread:.3f} AUC: the data sets the ceiling")
    ax.grid(axis="y", visible=False)
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=c, label=f) for f, c in FAMILY_COLORS.items() if f != "baseline"
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), title="Algorithm family")
    ax.set_xlim(s["lo"].min() - 0.004, s["hi"].max() + 0.012)
    return viz.save(
        fig,
        "fig_mod_01_auc_forest",
        subtitle=f"5x2 repeated stratified CV on {HEADLINE_SET} features. The do-nothing prior scores AUC 0.500.",
    )


def fig_probability_quality(folds: pd.DataFrame, order: list[str]) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.42 * len(order) + 1.9), sharey=True)
    specs = [
        ("log_loss", "Log loss (lower is better)"),
        ("brier", "Brier score (lower is better)"),
        ("ece", "Calibration error, ECE (lower is better)"),
    ]
    for ax, (metric, label) in zip(axes, specs, strict=True):
        g = folds.groupby("model")[metric].agg(["mean", "std"]).loc[order[::-1]]
        colours = [FAMILY_COLORS[_family_of(m)] for m in g.index]
        ax.barh(
            range(len(g)), g["mean"], xerr=g["std"], color=colours, alpha=0.9, error_kw={"lw": 1.2, "ecolor": viz.MUTED}
        )
        ax.set_xlabel(label)
        ax.set_xlim(g["mean"].min() * 0.6 if metric != "ece" else 0, None)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order)), order[::-1])
    fig.suptitle(
        "Accuracy of the predicted probabilities, not just their ranking",
        x=0.0,
        ha="left",
        fontweight="bold",
        fontsize=12.5,
    )
    fig.tight_layout()
    return viz.save(
        fig, "fig_mod_02_probability_quality", subtitle="Bars are fold means; whiskers are fold standard deviations"
    )


def fig_significance(tests: pd.DataFrame, order: list[str]) -> str:
    n = len(order)
    p = np.full((n, n), np.nan)
    d = np.zeros((n, n))
    idx = {m: i for i, m in enumerate(order)}
    for r in tests.itertuples():
        i, j = idx[r.a], idx[r.b]
        p[i, j] = p[j, i] = r.p_holm
        d[i, j], d[j, i] = r.mean_diff, -r.mean_diff
    fig, ax = plt.subplots(figsize=(8.6, 7.4))
    im = ax.imshow(d, cmap="RdBu", vmin=-0.05, vmax=0.05)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            star = "**" if p[i, j] < 0.01 else "*" if p[i, j] < 0.05 else ""
            ax.text(
                j,
                i,
                f"{d[i, j]:+.3f}{star}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(d[i, j]) > 0.03 else viz.INK,
            )
    ax.set_xticks(range(n), order, rotation=40, ha="right")
    ax.set_yticks(range(n), order)
    ax.set_title("Which AUC gaps are real? Row minus column, Holm-adjusted")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="AUC difference (row - column)")
    return viz.save(
        fig,
        "fig_mod_03_pairwise_significance",
        subtitle="* p<0.05, ** p<0.01 after Nadeau-Bengio correction and Holm adjustment for all pairs",
    )


def fig_cost_vs_accuracy(folds: pd.DataFrame) -> str:
    g = folds.groupby("model").agg(auc=("roc_auc", "mean"), seconds=("fit_seconds", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    for r in g.itertuples():
        ax.scatter(r.seconds, r.auc, s=150, color=FAMILY_COLORS[_family_of(r.model)], edgecolor="white", zorder=3)
        ax.annotate(r.model, (r.seconds, r.auc), xytext=(7, 5), textcoords="offset points", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("Mean training time per fold (seconds, log scale)")
    ax.set_ylabel("Cross-validated ROC AUC")
    best, cheap = g.sort_values("auc").iloc[-1], g[g["model"] == "Logistic (L2)"].iloc[0]
    ax.set_title(
        f"{best['model']} gains {best['auc'] - cheap['auc']:.3f} AUC over logistic regression for "
        f"{best['seconds'] / cheap['seconds']:.0f}x the training time"
    )
    return viz.save(fig, "fig_mod_04_cost_vs_accuracy")


def fig_nested_feature_sets(nested: pd.DataFrame) -> str:
    g = nested.groupby(["feature_set", "n_features"])["roc_auc"].agg(["mean", "std"]).reset_index()
    g["order"] = g["feature_set"].map({"context": 0, "+usage": 1, "+org_policy": 2, "+attitudes": 3})
    g = g.sort_values("order")
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.errorbar(range(len(g)), g["mean"], yerr=g["std"], color=viz.BLUE, marker="o", ms=9, lw=2.4, capsize=4)
    for i, r in enumerate(g.itertuples()):
        below = i == 0  # the first point sits at the foot of a steep line: put its label underneath
        ax.annotate(
            f"{r.mean:.3f}\n({r.n_features} features)",
            (i, r.mean),
            xytext=(0, -34 if below else 14),
            textcoords="offset points",
            ha="center",
            fontsize=9.5,
        )
        if i:
            ax.annotate(
                f"+{r.mean - g.iloc[i - 1]['mean']:.3f}",
                ((i - 1 + i) / 2, (r.mean + g.iloc[i - 1]["mean"]) / 2),
                xytext=(8, -16),
                textcoords="offset points",
                fontsize=9,
                color=viz.GREEN,
                fontweight="bold",
            )
    ax.set_xticks(
        range(len(g)),
        ["Who they are\n(context)", "+ how they use AI", "+ organisation policy", "+ attitudes\n(trust, pain points)"],
    )
    ax.set_ylabel("Cross-validated ROC AUC")
    ax.set_ylim(g["mean"].min() - 0.03, g["mean"].max() + 0.05)
    gains = g["mean"].diff().dropna().to_numpy()
    biggest = ["usage", "organisation policy", "attitudes"][int(np.argmax(gains))]
    ax.set_title(
        f"Demographics alone give AUC {g['mean'].iloc[0]:.2f}; adding {biggest} lifts it most (+{gains.max():.2f})"
    )
    return viz.save(
        fig, "fig_mod_05_nested_feature_sets", subtitle="LightGBM, 5x2 CV; whiskers are fold standard deviations"
    )


def fig_leave_family_out(loo: pd.DataFrame, full_auc: float) -> str:
    g = loo.groupby("dropped")["roc_auc"].agg(["mean", "std"])
    g["loss"] = full_auc - g["mean"]
    g = g.sort_values("loss")
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.barh(
        g.index,
        g["loss"],
        color=[viz.RED if v > 0.01 else viz.GREY for v in g["loss"]],
        xerr=g["std"],
        error_kw={"lw": 1.2, "ecolor": viz.MUTED},
    )
    for i, v in enumerate(g["loss"]):
        ax.text(max(v, 0) + 0.001, i, f"{v:+.3f}", va="center", fontsize=9.5)
    ax.axvline(0, color=viz.INK, lw=1)
    ax.set_xlabel("AUC lost when this feature family is removed from the full model")
    ax.set_title(
        f"Dropping {g.index[-1]} costs the most AUC ({g['loss'].iloc[-1]:.3f}); {g.index[0]} costs almost nothing"
    )
    ax.grid(axis="y", visible=False)
    return viz.save(fig, "fig_mod_06_leave_family_out", subtitle=f"Full model AUC = {full_auc:.3f}")


def fig_learning_curve(curve: pd.DataFrame) -> str:
    g = (
        curve.groupby(["part", "fraction"])
        .agg(n=("n", "mean"), mean=("roc_auc", "mean"), std=("roc_auc", "std"))
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    for part, colour in (("train", viz.ORANGE), ("validation", viz.BLUE)):
        s = g[g["part"] == part]
        ax.plot(s["n"], s["mean"], marker="o", color=colour, label=part.capitalize())
        ax.fill_between(s["n"], s["mean"] - s["std"], s["mean"] + s["std"], color=colour, alpha=0.18)
    ax.set_xlabel("Training rows")
    ax.set_ylabel("ROC AUC")
    ax.legend(loc="center right")
    val = g[g["part"] == "validation"].sort_values("n")
    train = g[g["part"] == "train"].sort_values("n")
    gap = train["mean"].iloc[-1] - val["mean"].iloc[-1]
    gain = val["mean"].iloc[-1] - val["mean"].iloc[-3]
    ax.set_title(f"Large train-validation gap ({gap:.2f}); the last doubling of data added {gain:+.3f} AUC")
    return viz.save(fig, "fig_mod_07_learning_curve", subtitle="LightGBM, 5 folds, bands are +/- 1 SD")


def fig_ordinal(ord_folds: pd.DataFrame) -> str:
    metrics = [
        ("qwk", "Quadratic weighted kappa (higher is better)"),
        ("mae", "Mean absolute error in levels (lower is better)"),
        ("roc_auc_binary", "Favorable-vs-not AUC (higher is better)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    order = list(ord_folds.groupby("model")["qwk"].mean().sort_values().index)
    for ax, (metric, label) in zip(axes, metrics, strict=True):
        g = ord_folds.groupby("model")[metric].agg(["mean", "std"]).loc[order]
        colours = [viz.BLUE if "Ordinal" in m else viz.ORANGE for m in g.index]
        ax.barh(range(len(g)), g["mean"], xerr=g["std"], color=colours, error_kw={"lw": 1.2, "ecolor": viz.MUTED})
        ax.set_yticks(range(len(g)), g.index if metric == "qwk" else [""] * len(g))
        ax.set_xlabel(label)
        ax.set_xlim(g["mean"].min() * 0.9, g["mean"].max() * 1.04)
        ax.grid(axis="y", visible=False)
    q = ord_folds.groupby("model")["qwk"].mean()
    m = ord_folds.groupby("model")["mae"].mean()
    ordinal_best = q[[i for i in q.index if "Ordinal" in i]].idxmax()
    fig.suptitle(
        f"Ordinal modelling changes agreement (kappa {q[ordinal_best] - q['Multiclass LightGBM']:+.3f}) "
        f"more than error (MAE {m[ordinal_best] - m['Multiclass LightGBM']:+.3f})",
        x=0.0,
        ha="left",
        fontweight="bold",
        fontsize=12.5,
    )
    fig.tight_layout()
    return viz.save(
        fig,
        "fig_mod_08_ordinal_vs_multiclass",
        subtitle="Blue: ordinal (cumulative) formulations. Orange: five unordered classes",
    )


def fig_oof_curves(oof: dict[str, np.ndarray], y: np.ndarray, names: list[str]) -> list[str]:
    """ROC overlay and reliability diagram of the out-of-fold predictions of the leading models."""
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    for name, colour in zip(names, viz.CYCLE, strict=False):
        fpr, tpr, _ = roc_curve(y, oof[name])
        ax.plot(fpr, tpr, color=colour, label=f"{name} (AUC {roc_auc_score(y, oof[name]):.3f})")
    ax.plot([0, 1], [0, 1], color=viz.GREY, ls="--", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right")
    aucs = [roc_auc_score(y, oof[n]) for n in names]
    ax.set_title(f"Leading models differ by only {max(aucs) - min(aucs):.3f} AUC in ROC space")
    paths = [
        viz.save(
            fig,
            "fig_mod_09_oof_roc",
            subtitle="Out-of-fold predictions, repeat 0 (each respondent scored by a model that never saw them)",
        )
    ]

    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    for name, colour in zip(names, viz.CYCLE, strict=False):
        t = E.calibration_table(y, oof[name], n_bins=10)
        ax.plot(
            t["mean_pred"],
            t["observed"],
            marker="o",
            color=colour,
            label=f"{name} (ECE {E.expected_calibration_error(y, oof[name]):.3f})",
        )
    ax.plot([0, 1], [0, 1], color=viz.GREY, ls="--", lw=1)
    ax.set_xlabel("Mean predicted probability (decile bins)")
    ax.set_ylabel("Observed favorable rate")
    ax.legend(loc="upper left")
    eces = [E.expected_calibration_error(y, oof[n]) for n in names]
    ax.set_title(f"Calibration error of the leaders ranges {min(eces):.3f} to {max(eces):.3f} ECE")
    paths.append(
        viz.save(fig, "fig_mod_10_oof_calibration", subtitle="Equal-count bins; the diagonal is perfect calibration")
    )
    return paths


# ---------------------------------------------------------------------------------------------------------------------
def render_figures(tables: dict | None = None) -> list[str]:
    """Draw every figure of this module from the saved result tables (no model fitting)."""
    t = tables or joblib.load(TABLES)
    folds, order, tests = t["folds"], t["order"], t["tests"]
    n_train, n_val = _fold_sizes()
    auc = summarise(folds, "roc_auc", n_train, n_val)
    top = [m for m in order if m != "Prior (dummy)"][:4]
    nested, loo = t["nested"], t["loo"]
    full_auc = nested[nested["feature_set"] == HEADLINE_SET]["roc_auc"].mean()
    paths = [
        fig_auc_forest(auc, len(order)),
        fig_probability_quality(folds, order),
        fig_significance(tests, order),
        fig_cost_vs_accuracy(folds),
        *fig_oof_curves(t["oof"], t["y"], top),
        fig_ordinal(t["ord_folds"]),
        fig_nested_feature_sets(nested),
        fig_leave_family_out(loo, full_auc),
        fig_learning_curve(t["curve"]),
    ]
    return paths


def _fold_sizes() -> tuple[int, int]:
    """(train, validation) sizes of one fold, derived from the training split and the CV design."""
    n = len(P.load_train())
    val = n // N_SPLITS
    return n - val, val


def run() -> dict:
    """Run all four studies, write figures and ``artifacts/compare.json``."""
    df = P.load_train()
    splits = make_splits(df)
    n_train, n_val = len(splits[0][0]), len(splits[0][1])
    out: dict = {"n_rows": len(df), "cv": f"{N_SPLITS}x{N_REPEATS} repeated stratified", "headline_set": HEADLINE_SET}

    folds, oof, cols = study_model_zoo(df, splits)
    folds.to_parquet(C.ARTIFACTS / "compare_zoo_folds.parquet", index=False)
    auc = summarise(folds, "roc_auc", n_train, n_val)
    order = list(auc["model"])
    tests = pairwise_tests(folds, "roc_auc", n_train, n_val)
    [m for m in order if m != "Prior (dummy)"][:4]
    margin = auc.iloc[0]["mean"] - auc["mean"]
    out["practically_equivalent_to_best"] = [
        m for m, d in zip(auc["model"], margin, strict=True) if d <= PRACTICAL_MARGIN_AUC and m != order[0]
    ]
    out["practical_margin_auc"] = PRACTICAL_MARGIN_AUC
    out["zoo"] = {
        "n_features": len(cols),
        "auc": auc.round(4).to_dict("records"),
        "log_loss": folds.groupby("model")["log_loss"].mean().round(4).to_dict(),
        "brier": folds.groupby("model")["brier"].mean().round(4).to_dict(),
        "ece": folds.groupby("model")["ece"].mean().round(4).to_dict(),
        "fit_seconds": folds.groupby("model")["fit_seconds"].mean().round(2).to_dict(),
        "best_model": order[0],
        "significant_vs_best": tests[(tests["a"] == order[0]) | (tests["b"] == order[0])].round(4).to_dict("records"),
    }
    ord_folds, _ = study_ordinal(df, splits)
    out["ordinal"] = (
        ord_folds.groupby("model")[["qwk", "mae", "accuracy", "macro_f1", "roc_auc_binary"]]
        .mean()
        .round(4)
        .to_dict("index")
    )

    nested, loo = study_feature_sets(df, splits)
    out["feature_sets"] = nested.groupby("feature_set")["roc_auc"].mean().round(4).to_dict()
    full_auc = nested[nested["feature_set"] == HEADLINE_SET]["roc_auc"].mean()
    out["leave_family_out_auc_loss"] = (full_auc - loo.groupby("dropped")["roc_auc"].mean()).round(4).to_dict()

    curve = study_learning_curve(df, splits)
    out["learning_curve"] = curve.groupby(["part", "n"])["roc_auc"].mean().round(4).reset_index().to_dict("records")

    joblib.dump(
        {
            "folds": folds,
            "ord_folds": ord_folds,
            "nested": nested,
            "loo": loo,
            "curve": curve,
            "oof": oof,
            "y": df[C.TARGET_BINARY].to_numpy(),
            "order": order,
            "tests": tests,
        },
        TABLES,
    )  # own, git-ignored cache
    render_figures()
    ARTIFACT.write_text(json.dumps(out, indent=2, default=float))
    return {
        "best": out["zoo"]["best_model"],
        "auc": auc.iloc[0][["mean", "lo", "hi"]].astype(float).round(4).to_dict(),
        "feature_sets": out["feature_sets"],
    }


if __name__ == "__main__":
    import sys

    print(render_figures() if "--render" in sys.argv else run())
