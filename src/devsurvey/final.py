"""Final evaluation: the one and only time the sealed test split is opened.

Procedure (all fitting on the training split, all reporting on the test split)
--------------------------------------------------------------------------------
1. Refit the tuned winner on the full training split.
2. Calibrate: an isotonic map is learned from *out-of-fold training predictions*, so the test set never influences it.
3. Pick the decision threshold on those same out-of-fold predictions (maximising balanced accuracy).
4. Score the test split once: metrics with bootstrap CIs, paired comparisons with baselines, subgroup behaviour,
   permutation importance and decision-curve net benefit.

Everything the test split produces is written to ``artifacts/test_predictions.parquet`` and ``artifacts/final.json`` so
later stages (interpretation, report) reuse it instead of touching the test data again.
"""

from __future__ import annotations

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from . import config as C
from . import evaluate as E
from . import features as F
from . import models as M
from . import pipeline as P
from . import tune as T
from . import viz

FINAL_MODEL = C.ARTIFACTS / "final_model.joblib"
PREDICTIONS = C.ARTIFACTS / "test_predictions.parquet"
ARTIFACT = C.ARTIFACTS / "final.json"
N_BOOT = 1000
N_PERM_REPEATS = 8
MIN_SUBGROUP = 80  # smaller subgroups are too noisy to report
TOP_SUBGROUP_LEVELS = 8


def load_best_params() -> tuple[str, dict]:
    """Winner name and its tuned hyperparameters from the tuning stage."""
    stored = json.loads(T.BEST_PARAMS.read_text())
    winner = stored["winner"]
    return winner, stored[winner]


def fit_final(train: pd.DataFrame, cols: list[str], winner: str, params: dict):
    """Refit the tuned winner on the whole training split."""
    return T.build(winner, train, cols, params).fit(train[cols], train[C.TARGET_BINARY].astype(int))


def oof_predictions(winner: str, params: dict, train: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Out-of-fold training predictions: what the model says about rows it was not fitted on."""
    cv = StratifiedKFold(5, shuffle=True, random_state=C.SEED + 7)
    estimator = T.build(winner, train, cols, params)
    return cross_val_predict(
        estimator, train[cols], train[C.TARGET_BINARY].astype(int), cv=cv, method="predict_proba", n_jobs=2
    )[:, 1]


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximising balanced accuracy (Youden's J) on out-of-fold predictions."""
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def net_benefit(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Decision-curve net benefit: true positives minus weighted false positives, per respondent.

    At a threshold t the model is worth using only if its net benefit beats both 'treat everyone' and 'treat no one'.
    """
    n = len(y)
    out = []
    for t in thresholds:
        pred = p >= t
        tp = np.sum(pred & (y == 1))
        fp = np.sum(pred & (y == 0))
        out.append(tp / n - fp / n * t / (1 - t))
    return np.array(out)


def subgroup_table(test: pd.DataFrame, p: np.ndarray, by: str, levels: list[str] | None = None) -> pd.DataFrame:
    """AUC (with bootstrap CI) and calibration gap (mean prediction minus observed rate) per level of `by`."""
    rows = []
    values = test[by].fillna("Missing")
    for level in levels or list(values.value_counts().head(TOP_SUBGROUP_LEVELS).index):
        mask = (values == level).to_numpy()
        y = test.loc[mask, C.TARGET_BINARY].to_numpy()
        if mask.sum() < MIN_SUBGROUP or len(np.unique(y)) < 2:
            continue
        est, lo, hi = E.bootstrap_ci(roc_auc_score, y, p[mask], n_boot=400, seed=C.SEED)
        rows.append(
            {
                "variable": by,
                "level": str(level),
                "n": int(mask.sum()),
                "auc": est,
                "lo": lo,
                "hi": hi,
                "calibration_gap": float(p[mask].mean() - y.mean()),
                "observed": float(y.mean()),
            }
        )
    return pd.DataFrame(rows)


def permutation_importance(model, test: pd.DataFrame, cols: list[str], families: dict[str, list[str]], seed: int):
    """Increase in test log loss when a column (or a whole feature family) is shuffled, over several repeats."""
    from sklearn.metrics import log_loss

    rng = np.random.default_rng(seed)
    y = test[C.TARGET_BINARY].to_numpy()
    base = log_loss(y, model.predict_proba(test[cols])[:, 1])

    def damage(group: list[str]) -> list[float]:
        scores = []
        for _ in range(N_PERM_REPEATS):
            shuffled = test[cols].copy()
            perm = rng.permutation(len(test))
            for (
                col
            ) in group:  # same permutation for every column: keeps within-family structure and each column's dtype
                shuffled[col] = shuffled[col].iloc[perm].set_axis(shuffled.index)  # keeps dtype, unlike .to_numpy()
            scores.append(log_loss(y, model.predict_proba(shuffled)[:, 1]) - base)
        return scores

    single = {c: damage([c]) for c in cols}
    grouped = {f: damage(c) for f, c in families.items()}
    return single, grouped


# ---------------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------------
def fig_roc_pr(y, p_cal, auc_ci, ap_ci) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    fpr, tpr, _ = roc_curve(y, p_cal)
    axes[0].plot(fpr, tpr, color=viz.BLUE)
    axes[0].fill_between(fpr, tpr, alpha=0.12, color=viz.BLUE)
    axes[0].plot([0, 1], [0, 1], color=viz.GREY, ls="--", lw=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate")
    axes[0].set_title(f"ROC AUC {auc_ci[0]:.3f} (95% CI {auc_ci[1]:.3f} to {auc_ci[2]:.3f})")
    prec, rec, _ = precision_recall_curve(y, p_cal)
    axes[1].plot(rec, prec, color=viz.ORANGE)
    axes[1].fill_between(rec, prec, alpha=0.12, color=viz.ORANGE)
    axes[1].axhline(y.mean(), color=viz.GREY, ls="--", lw=1, label=f"prevalence {y.mean():.2f}")
    axes[1].set(xlabel="Recall", ylabel="Precision", ylim=(0.4, 1.02))
    axes[1].legend(loc="lower left")
    axes[1].set_title(f"PR AUC {ap_ci[0]:.3f} (95% CI {ap_ci[1]:.3f} to {ap_ci[2]:.3f})")
    fig.tight_layout()
    return viz.save(fig, "fig_fin_01_roc_pr", subtitle="Sealed test split, calibrated tuned model")


def fig_calibration(y, p_raw, p_cal) -> str:
    fig, (ax, hist) = plt.subplots(2, 1, figsize=(6.8, 7.6), gridspec_kw={"height_ratios": [3.2, 1]}, sharex=True)
    for p, colour, label in ((p_raw, viz.ORANGE, "Raw booster"), (p_cal, viz.BLUE, "Isotonic-calibrated")):
        t = E.calibration_table(y, p, n_bins=10)
        ax.plot(
            t["mean_pred"],
            t["observed"],
            marker="o",
            color=colour,
            label=f"{label} (ECE {E.expected_calibration_error(y, p):.3f})",
        )
    ax.plot([0, 1], [0, 1], color=viz.GREY, ls="--", lw=1)
    ax.set_ylabel("Observed favorable rate")
    ax.legend(loc="upper left")
    ax.set_title("Calibration: a stated 70% really is about 70%")
    hist.hist(
        [p_cal[y == 0], p_cal[y == 1]],
        bins=25,
        color=[viz.ORANGE, viz.BLUE],
        label=["not favorable", "favorable"],
        stacked=True,
    )
    hist.set(xlabel="Predicted probability of favorable", ylabel="Respondents")
    hist.legend(loc="upper center", ncol=2)
    fig.tight_layout()
    return viz.save(fig, "fig_fin_02_calibration", subtitle="Sealed test split; equal-count bins")


def fig_confusion(y, p_cal, threshold) -> str:
    cm = confusion_matrix(y, p_cal >= threshold)
    pct_rows = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.8, 5))
    ax.imshow(pct_rows, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}\n{pct_rows[i, j]:.0%}",
                ha="center",
                va="center",
                color="white" if pct_rows[i, j] > 0.5 else viz.INK,
                fontsize=12,
                fontweight="bold",
            )
    ax.set_xticks([0, 1], ["Not favorable", "Favorable"])
    ax.set_yticks([0, 1], ["Not favorable", "Favorable"])
    ax.set(xlabel="Predicted", ylabel="Actual")
    ax.set_title(f"Confusion matrix at threshold {threshold:.2f}")
    ax.grid(False)
    return viz.save(
        fig, "fig_fin_03_confusion", subtitle="Row percentages; threshold chosen on training out-of-fold predictions"
    )


def fig_ordinal_confusion(y_true, proba) -> str:
    pred = proba.argmax(axis=1) + 1
    cm = confusion_matrix(y_true, pred, labels=[1, 2, 3, 4, 5])
    rows = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(rows, cmap="Blues", vmin=0, vmax=0.7)
    for i in range(5):
        for j in range(5):
            ax.text(
                j,
                i,
                f"{rows[i, j]:.0%}",
                ha="center",
                va="center",
                color="white" if rows[i, j] > 0.4 else viz.INK,
                fontsize=10,
            )
    labels = ["Very\nunfav.", "Somewhat\nunfav.", "Neutral", "Somewhat\nfav.", "Very\nfav."]
    ax.set_xticks(range(5), labels)
    ax.set_yticks(range(5), labels)
    ax.set(xlabel="Predicted level", ylabel="Actual level")
    ax.set_title("Five-level sentiment: errors cluster next to the diagonal")
    ax.grid(False)
    return viz.save(fig, "fig_fin_04_ordinal_confusion", subtitle="Ordinal model, sealed test split; row percentages")


def _clip(text: str, width: int) -> str:
    """Shorten a label with an ellipsis so truncation is visible rather than silent."""
    return text if len(text) <= width else text[: width - 1].rstrip() + "…"


def fig_baselines(rows: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, metric, label in (
        (axes[0], "roc_auc", "ROC AUC (higher is better)"),
        (axes[1], "log_loss", "Log loss (lower is better)"),
    ):
        r = rows.iloc[::-1]
        colours = [viz.BLUE if m.startswith("Final") else viz.GREY for m in r["model"]]
        ax.barh(r["model"], r[metric], color=colours)
        ax.errorbar(
            r[metric],
            range(len(r)),
            xerr=[r[metric] - r[f"{metric}_lo"], r[f"{metric}_hi"] - r[metric]],
            fmt="none",
            ecolor=viz.INK,
            capsize=3,
        )
        ax.set_xlabel(label)
        ax.set_xlim(r[metric].min() * 0.8 if metric == "roc_auc" else r[metric].min() * 0.85, None)
        ax.grid(axis="y", visible=False)
    axes[1].set_yticklabels([])
    real = rows[~rows["model"].str.startswith("Prior")]
    spread = real["roc_auc"].max() - real["roc_auc"].min()
    final_auc = float(rows.loc[rows["model"].str.startswith("Final"), "roc_auc"].iloc[0])
    fig.suptitle(
        f"Four very different models land within {spread:.3f} AUC of each other (final model {final_auc:.3f}),\n"
        "all far above the do-nothing prior: the data, not the algorithm, sets the ceiling",
        x=0.0,
        ha="left",
        fontweight="bold",
        fontsize=12.5,
    )
    fig.tight_layout()
    return viz.save(fig, "fig_fin_05_baselines", subtitle="Whiskers are bootstrap 95% CIs (1,000 resamples)")


def fig_subgroups(table: pd.DataFrame, overall_auc: float) -> str:
    table = table.reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.34 * len(table) + 2.2), sharey=True)
    y = range(len(table))[::-1]
    labels = [f"{r.variable}: {_clip(r.level, 38)} (n={r.n})" for r in table.itertuples()]
    axes[0].errorbar(
        table["auc"],
        list(y),
        xerr=[table["auc"] - table["lo"], table["hi"] - table["auc"]],
        fmt="o",
        color=viz.BLUE,
        ecolor=viz.BLUE,
        capsize=3,
    )
    axes[0].axvline(overall_auc, color=viz.GREY, ls="--", lw=1.2, label=f"overall {overall_auc:.3f}")
    axes[0].set(xlabel="ROC AUC (bootstrap 95% CI)")
    axes[0].legend(loc="lower left")
    axes[0].set_title("Discrimination by subgroup")
    axes[1].barh(
        list(y),
        table["calibration_gap"],
        color=[viz.RED if abs(g) > 0.05 else viz.GREEN for g in table["calibration_gap"]],
    )
    axes[1].axvline(0, color=viz.INK, lw=1)
    axes[1].set(xlabel="Mean prediction minus observed rate (calibration gap)")
    axes[1].set_title("Systematic over/under-prediction")
    axes[0].set_yticks(list(y), labels)
    for ax in axes:
        ax.grid(axis="y", visible=False)
    worst = table.loc[table["auc"].idxmin()]
    n_red = int((table["calibration_gap"].abs() > 0.05).sum())
    fig.suptitle(
        f"Ranking quality holds across most groups (lowest: {worst.variable.lower()} {_clip(worst.level, 24)}, "
        f"AUC {worst.auc:.2f}, n={worst.n});\n{n_red} of {len(table)} groups are mis-calibrated by more than 5 points",
        x=0.0,
        ha="left",
        fontweight="bold",
        fontsize=12.5,
    )
    fig.tight_layout()
    return viz.save(
        fig,
        "fig_fin_06_subgroups",
        subtitle="Subgroups with at least 80 respondents; red bars exceed 5 percentage points",
    )


def fig_permutation(single: dict, grouped: dict) -> list[str]:
    paths = []
    g = pd.DataFrame({k: [np.mean(v), np.std(v)] for k, v in grouped.items()}, index=["mean", "sd"]).T.sort_values(
        "mean"
    )
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    ax.barh(g.index, g["mean"], xerr=g["sd"], color=viz.PURPLE, error_kw={"lw": 1.2, "ecolor": viz.MUTED})
    ax.set_xlabel("Increase in test log loss when the whole family is shuffled")
    ax.set_title("Attitudes carry most of the predictive signal")
    ax.grid(axis="y", visible=False)
    paths.append(
        viz.save(fig, "fig_fin_07_permutation_families", subtitle="Mean over repeated permutations; whiskers are SD")
    )

    s = (
        pd.DataFrame({k: [np.mean(v), np.std(v)] for k, v in single.items()}, index=["mean", "sd"])
        .T.sort_values("mean")
        .tail(18)
    )
    fig, ax = plt.subplots(figsize=(8, 6.4))
    ax.barh(s.index, s["mean"], xerr=s["sd"], color=viz.TEAL, error_kw={"lw": 1.2, "ecolor": viz.MUTED})
    ax.set_xlabel("Increase in test log loss when this feature is shuffled")
    ax.set_title("The 18 most important individual features")
    ax.grid(axis="y", visible=False)
    paths.append(viz.save(fig, "fig_fin_08_permutation_features"))
    return paths


def fig_decision_curve(y, p_cal) -> str:
    thr = np.linspace(0.05, 0.9, 60)
    model = net_benefit(y, p_cal, thr)
    prevalence = y.mean()
    treat_all = prevalence - (1 - prevalence) * thr / (1 - thr)
    fig, ax = plt.subplots(figsize=(7.8, 5))
    ax.plot(thr, model, color=viz.BLUE, label="Model")
    ax.plot(thr, treat_all, color=viz.ORANGE, label="Assume everyone is favorable")
    ax.axhline(0, color=viz.GREY, label="Assume no one is")
    ax.set(xlabel="Threshold probability", ylabel="Net benefit per respondent", ylim=(-0.05, prevalence + 0.03))
    ax.legend()
    ax.set_title("Decision curve: the model adds value across the useful range of thresholds")
    return viz.save(fig, "fig_fin_09_decision_curve", subtitle="Sealed test split")


# ---------------------------------------------------------------------------------------------------------------------
def run() -> dict:
    """Train the final models, open the test split once, and write all evidence."""
    train, test = P.load_split()
    cols = F.feature_set("+attitudes", train)
    winner, params = load_best_params()
    elastic_params = json.loads(T.BEST_PARAMS.read_text())["Logistic (elastic net)"]

    model = fit_final(train, cols, winner, params)
    oof = oof_predictions(winner, params, train, cols)
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.999).fit(oof, train[C.TARGET_BINARY])
    threshold = best_threshold(train[C.TARGET_BINARY].to_numpy(), calibrator.predict(oof))

    # ---- the single look at the test split --------------------------------------------------------------------
    y = test[C.TARGET_BINARY].to_numpy().astype(int)
    p_raw = model.predict_proba(test[cols])[:, 1]
    p_cal = calibrator.predict(p_raw)

    def ci(fn):
        return E.bootstrap_ci(fn, y, p_cal, n_boot=N_BOOT, seed=C.SEED)

    auc_ci, ap_ci = ci(roc_auc_score), ci(average_precision_score)
    metrics = {k: round(v, 4) for k, v in E.binary_metrics(y, p_cal, threshold).items()}
    metrics_raw = {k: round(v, 4) for k, v in E.binary_metrics(y, p_raw).items()}

    baselines = {
        "Prior (dummy)": np.full(len(y), train[C.TARGET_BINARY].mean()),
        "Elastic net (tuned)": T.build("Logistic (elastic net)", train, cols, elastic_params)
        .fit(train[cols], train[C.TARGET_BINARY].astype(int))
        .predict_proba(test[cols])[:, 1],
        "Stacked ensemble (default, best in CV)": M.build_stack(train, cols)
        .fit(train[cols], train[C.TARGET_BINARY].astype(int))
        .predict_proba(test[cols])[:, 1],
        f"Default {winner}": (M.build_lightgbm if winner == "LightGBM" else M.build_xgboost)(train, cols)
        .fit(train[cols], train[C.TARGET_BINARY].astype(int))
        .predict_proba(test[cols])[:, 1],
        f"Final tuned {winner} (calibrated)": p_cal,
    }
    from sklearn.metrics import log_loss

    rows = []
    for name, p in baselines.items():
        row = {"model": name}
        for metric, fn in (
            ("roc_auc", roc_auc_score),
            ("log_loss", lambda a, b: log_loss(a, np.clip(b, 1e-6, 1 - 1e-6))),
        ):
            if name == "Prior (dummy)" and metric == "roc_auc":
                row.update({metric: 0.5, f"{metric}_lo": 0.5, f"{metric}_hi": 0.5})
                continue
            est, lo, hi = E.bootstrap_ci(fn, y, p, n_boot=400, seed=C.SEED)
            row.update({metric: est, f"{metric}_lo": lo, f"{metric}_hi": hi})
        rows.append(row)
    baseline_rows = pd.DataFrame(rows)

    # Ordinal model on the 5-level target, same tuned hyperparameters
    ordinal_template = M.build_ordinal(train, cols, "lightgbm")
    ordinal_template.set_params(
        **{"cumulativeordinal__base__" + k: v for k, v in params.items()} if winner == "LightGBM" else {}
    )
    ordinal = ordinal_template.fit(train[cols], train[C.TARGET_ORDINAL].astype(int))
    proba5 = ordinal.predict_proba(test[cols])
    ord_metrics = {
        k: round(v, 4)
        for k, v in E.ordinal_metrics(test[C.TARGET_ORDINAL].to_numpy(), proba5, ordinal.steps[-1][1].classes_).items()
    }

    subgroup = pd.concat(
        [
            subgroup_table(
                test.assign(**{"Age group": test["age"].map({v: k for k, v in C.AGE_MAP.items()})}), p_cal, "Age group"
            )
        ]
        + [subgroup_table(test, p_cal, by) for by in ("Role", "Country", "Employment", "CodeMain")]
    )
    single, grouped = permutation_importance(model, test, cols, F.family_columns(test), seed=C.SEED)

    # ---- artifacts and figures ----------------------------------------------------------------------------------
    pd.DataFrame(
        {C.ID_COL: test[C.ID_COL], "y": y, "p_raw": p_raw, "p_cal": p_cal, "ordinal_expected": proba5 @ np.arange(1, 6)}
    ).to_parquet(PREDICTIONS, index=False)
    # The bundle is pickled with joblib: it is a local, git-ignored artifact that only this project loads back.
    joblib.dump(
        {"model": model, "calibrator": calibrator, "ordinal": ordinal, "threshold": threshold, "cols": cols},
        FINAL_MODEL,
    )
    subgroup.to_csv(C.ARTIFACTS / "final_subgroups.csv", index=False)

    fig_roc_pr(y, p_cal, auc_ci, ap_ci)
    fig_calibration(y, p_raw, p_cal)
    fig_confusion(y, p_cal, threshold)
    fig_ordinal_confusion(test[C.TARGET_ORDINAL].to_numpy().astype(int), proba5)
    fig_baselines(baseline_rows)
    fig_subgroups(subgroup, auc_ci[0])
    fig_permutation(single, grouped)
    fig_decision_curve(y, p_cal)

    result = {
        "winner": winner,
        "n_train": len(train),
        "n_test": len(test),
        "threshold": round(threshold, 4),
        "test_auc": [round(v, 4) for v in auc_ci],
        "test_pr_auc": [round(v, 4) for v in ap_ci],
        "test_metrics_calibrated": metrics,
        "test_metrics_raw": metrics_raw,
        "ordinal_test_metrics": ord_metrics,
        "baselines": baseline_rows.round(4).to_dict("records"),
        "family_permutation": {k: round(float(np.mean(v)), 4) for k, v in grouped.items()},
        "top_features": dict(
            sorted(((k, round(float(np.mean(v)), 4)) for k, v in single.items()), key=lambda kv: -kv[1])[:12]
        ),
        "subgroup_worst_auc": subgroup.nsmallest(3, "auc")[["variable", "level", "n", "auc"]]
        .round(3)
        .to_dict("records"),
        "subgroup_max_abs_calibration_gap": round(float(subgroup["calibration_gap"].abs().max()), 4),
    }
    ARTIFACT.write_text(json.dumps(result, indent=2, default=float))
    return {"auc": result["test_auc"], "ece": metrics["ece"], "qwk": ord_metrics["qwk"]}


if __name__ == "__main__":
    print(run())
