"""Hyperparameter tuning with Bayesian optimisation (Optuna TPE), plus an honest estimate of tuning optimism.

Method
------
* The objective is mean **log loss** over 5 stratified folds of the training split. Log loss is a proper scoring
  rule: unlike accuracy or AUC it rewards well-calibrated probabilities, which is what a survey estimate needs.
* A median pruner stops hopeless trials after the first folds, so the budget goes to promising regions.
* Scores of the *winning* configuration on the same folds it was tuned on are optimistically biased. To measure that
  bias, :func:`nested_cv` re-runs the whole tuning procedure inside each outer fold and scores on rows the tuner never
  saw. The gap between the two is reported, not hidden.
"""

from __future__ import annotations

import json
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from . import config as C
from . import features as F
from . import models as M
from . import pipeline as P
from . import viz

optuna.logging.set_verbosity(optuna.logging.WARNING)

TUNE_FOLDS = 5
TRIALS = {"LightGBM": 70, "XGBoost": 45, "Logistic (elastic net)": 30}  # the slow saga solver gets the smallest budget
NESTED_OUTER, NESTED_INNER_FOLDS, NESTED_INNER_TRIALS = 5, 3, 18
# Candidates for the *final* model. The interpretation stage uses exact TreeSHAP, so the final model must be a tree
# booster. Tuned elastic net and the stacked ensemble are still evaluated, as equal-footing baselines, in `final`.
FINAL_CANDIDATES = ("LightGBM", "XGBoost")
BEST_PARAMS = C.ARTIFACTS / "best_params.json"
ARTIFACT = C.ARTIFACTS / "tune.json"


def suggest(trial: optuna.Trial, model: str) -> dict:
    """The search space per model. Ranges are wide on a log scale where the effect is multiplicative."""
    if model == "LightGBM":
        return {
            "num_leaves": trial.suggest_int("num_leaves", 8, 128, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 700),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 120, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            "cat_smooth": trial.suggest_float("cat_smooth", 1, 60, log=True),
        }
    if model == "XGBoost":
        return {
            "max_depth": trial.suggest_int("max_depth", 2, 9),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 700),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 30, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 2.0),
        }
    if model == "Logistic (elastic net)":
        return {
            "C": trial.suggest_float("C", 1e-3, 10, log=True),
            "l1_ratio": trial.suggest_float("l1_ratio", 0.02, 0.98),
        }
    raise ValueError(model)


def build(model: str, df: pd.DataFrame, cols: list[str], params: dict):
    """Instantiate a pipeline of the named model with tuned parameters."""
    builder = {"LightGBM": M.build_lightgbm, "XGBoost": M.build_xgboost, "Logistic (elastic net)": M.build_elastic_net}[
        model
    ]
    return builder(df, cols, **params)


def make_folds(df: pd.DataFrame, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    return list(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(df, df[C.TARGET_ORDINAL].astype(int)))


def cv_score(model: str, df, cols, params, folds, trial: optuna.Trial | None = None) -> tuple[float, float]:
    """Mean (log loss, AUC) over folds. If a trial is given, report progress so the pruner can stop weak trials."""
    losses, aucs = [], []
    for step, (tr, va) in enumerate(folds):
        fit = build(model, df.iloc[tr], cols, params).fit(df.iloc[tr][cols], df.iloc[tr][C.TARGET_BINARY].astype(int))
        p = fit.predict_proba(df.iloc[va][cols])[:, 1]
        y = df.iloc[va][C.TARGET_BINARY].to_numpy()
        losses.append(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)))
        aucs.append(roc_auc_score(y, p))
        if trial is not None:
            trial.report(float(np.mean(losses)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return float(np.mean(losses)), float(np.mean(aucs))


def tune_model(model: str, df: pd.DataFrame, cols: list[str], n_trials: int, folds, seed: int = C.SEED) -> optuna.Study:
    """Optimise one model. TPE sampler for sample-efficient search, median pruner for early stopping."""
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=12),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1),
    )

    def objective(trial: optuna.Trial) -> float:
        loss, auc = cv_score(model, df, cols, suggest(trial, model), folds, trial)
        trial.set_user_attr("auc", auc)
        return loss

    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study


def _outer_fold(model: str, df, cols, outer_tr, outer_va, fold: int) -> dict:
    """One outer fold of nested CV: tune on the outer-train rows only, score on the outer-validation rows."""
    inner_df = df.iloc[outer_tr].reset_index(drop=True)
    inner_folds = make_folds(inner_df, NESTED_INNER_FOLDS, C.SEED + fold)
    study = tune_model(model, inner_df, cols, NESTED_INNER_TRIALS, inner_folds, seed=C.SEED + fold)
    best = study.best_trial.params
    out = df.iloc[outer_va]
    fit = build(model, inner_df, cols, best).fit(inner_df[cols], inner_df[C.TARGET_BINARY].astype(int))
    default = build(model, inner_df, cols, {}).fit(inner_df[cols], inner_df[C.TARGET_BINARY].astype(int))
    y = out[C.TARGET_BINARY].to_numpy()
    p_t, p_d = fit.predict_proba(out[cols])[:, 1], default.predict_proba(out[cols])[:, 1]
    return {
        "fold": fold,
        "tuned_loss": log_loss(y, p_t),
        "default_loss": log_loss(y, p_d),
        "tuned_auc": roc_auc_score(y, p_t),
        "default_auc": roc_auc_score(y, p_d),
    }


def nested_cv(model: str, df, cols) -> pd.DataFrame:
    """Unbiased score of the 'tune then fit' procedure, versus the default hyperparameters, on untouched outer folds."""
    outer = make_folds(df, NESTED_OUTER, C.SEED + 99)
    rows = Parallel(n_jobs=2)(delayed(_outer_fold)(model, df, cols, tr, va, k) for k, (tr, va) in enumerate(outer))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------------
def fig_history(studies: dict[str, optuna.Study]) -> str:
    """Convergence of each search. The title reports *when* each best trial was found, nothing more."""
    fig, axes = plt.subplots(1, len(studies), figsize=(5.4 * len(studies), 4.8), sharey=False)
    found_at = []
    for ax, (name, study) in zip(np.atleast_1d(axes), studies.items(), strict=True):
        done = [t for t in study.trials if t.value is not None]
        values = np.array([t.value for t in done])
        best = np.minimum.accumulate(values)
        ax.scatter([t.number for t in done], values, s=22, color=viz.GREY, alpha=0.75, label="trial")
        ax.plot([t.number for t in done], best, color=viz.BLUE, lw=2.4, label="best so far")
        best_trial = study.best_trial.number
        ax.scatter([best_trial], [study.best_value], s=120, color=viz.ORANGE, zorder=4, edgecolor="white", label="best")
        pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
        ax.set_title(f"{name}\n{len(done)} completed, {pruned} pruned", fontsize=11)
        ax.set_xlabel("Trial")
        ax.set_ylabel("CV log loss (lower is better)")
        ax.set_ylim(
            best.min() - 0.002, np.percentile(values, 75)
        )  # clip early outliers so the converged region is visible
        found_at.append(f"{name} {best_trial + 1}/{len(study.trials)}")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Best trial found at: " + "; ".join(found_at), x=0.0, ha="left", fontweight="bold", fontsize=12.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return viz.save(
        fig,
        "fig_tun_01_optimisation_history",
        subtitle="A best trial near the end of the budget (e.g. XGBoost) means more trials could still help.",
    )


def fig_importance(study: optuna.Study, name: str, slug: str) -> str:
    imp = optuna.importance.get_param_importances(study)
    items = sorted(imp.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(7.6, 0.45 * len(items) + 1.4))
    ax.barh([k for k, _ in items], [v for _, v in items], color=viz.TEAL)
    ax.set_xlabel("Share of explained variation in CV log loss (fANOVA)")
    ax.set_title(f"{name}: only a few hyperparameters matter")
    ax.grid(axis="y", visible=False)
    return viz.save(fig, f"fig_tun_02_importance_{slug}")


def fig_slices(study: optuna.Study, name: str, slug: str, k: int = 4) -> str:
    imp = optuna.importance.get_param_importances(study)
    top = list(imp)[:k]
    done = [t for t in study.trials if t.value is not None]
    fig, axes = plt.subplots(1, k, figsize=(3.6 * k, 3.8), sharey=True)
    for ax, param in zip(np.atleast_1d(axes), top, strict=True):
        xs, ys = [t.params[param] for t in done], [t.value for t in done]
        ax.scatter(xs, ys, c=range(len(done)), cmap="viridis", s=22)
        ax.set_xlabel(param)
        if param in {
            "learning_rate",
            "num_leaves",
            "reg_lambda",
            "reg_alpha",
            "C",
            "min_child_samples",
            "cat_smooth",
            "min_child_weight",
        }:
            ax.set_xscale("log")
    np.atleast_1d(axes)[0].set_ylabel("CV log loss")
    fig.suptitle(
        f"{name}: where the good configurations live (colour = trial order)",
        x=0.0,
        ha="left",
        fontweight="bold",
        fontsize=12,
    )
    fig.tight_layout()
    return viz.save(fig, f"fig_tun_03_slices_{slug}")


def fig_parallel(study: optuna.Study, name: str, slug: str) -> str:
    done = [t for t in study.trials if t.value is not None]
    params = list(done[0].params)
    data = np.array([[t.params[p] for p in params] for t in done], dtype=float)
    scaled = (data - data.min(axis=0)) / np.where(np.ptp(data, axis=0) == 0, 1, np.ptp(data, axis=0))
    loss = np.array([t.value for t in done])
    order = np.argsort(-loss)  # draw the worst first so the best sit on top
    fig, ax = plt.subplots(figsize=(1.15 * len(params) + 3, 4.8))
    norm = plt.Normalize(loss.min(), np.percentile(loss, 80))
    for i in order:
        ax.plot(range(len(params)), scaled[i], color=plt.cm.viridis_r(norm(loss[i])), alpha=0.75, lw=1.4)
    ax.set_xticks(range(len(params)), params, rotation=30, ha="right")
    ax.set_yticks([0, 1], ["min", "max"])
    ax.set_title(f"{name}: parameter combinations of the best (dark) vs worst (light) trials")
    ax.grid(axis="x", visible=True)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis_r"), ax=ax, label="CV log loss")
    return viz.save(fig, f"fig_tun_04_parallel_{slug}")


def fig_nested(nested: pd.DataFrame, naive_tuned_loss: float, model: str) -> str:
    """Dot plot (axis need not start at zero) of default, honestly-tuned and naively-scored log loss."""
    rows = [
        (
            "Default hyperparameters\n(outer folds)",
            nested["default_loss"].mean(),
            nested["default_loss"].std(),
            viz.GREY,
        ),
        (
            "Tuned, scored honestly\n(nested CV, outer folds)",
            nested["tuned_loss"].mean(),
            nested["tuned_loss"].std(),
            viz.BLUE,
        ),
        ("Tuned, scored on the\nfolds it was tuned on", naive_tuned_loss, 0.0, viz.ORANGE),
    ]
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    for i, (_label, mean, sd, colour) in enumerate(rows[::-1]):
        ax.errorbar(mean, i, xerr=sd, fmt="o", ms=11, color=colour, capsize=5, lw=2.2)
        ax.text(mean, i + 0.22, f"{mean:.4f}", ha="center", fontsize=10.5, color=viz.INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_xlabel("Log loss (lower is better); whiskers are SD across the 5 outer folds")
    gain = rows[0][1] - rows[1][1]
    optimism = rows[1][1] - rows[2][1]
    ax.set_title(
        f"Tuning gains {gain:.3f} log loss honestly;\nthe naive score overstates it by {optimism:.3f}", loc="left"
    )
    ax.grid(axis="y", visible=False)
    return viz.save(fig, "fig_tun_05_nested_cv", subtitle=f"{model}; the tuner never sees outer-validation rows")


def _checkpoint(slug: str):
    return C.ARTIFACTS / f"tune_ckpt_{slug}.joblib"  # git-ignored cache: a finished study is never recomputed


def load_or_tune(model: str, df, cols, n_trials: int, folds) -> optuna.Study:
    """Resume-friendly tuning: reuse a finished study from disk, otherwise run it and checkpoint immediately.

    Long searches fail for boring reasons (a bug in a later stage, a killed process). Saving each study as soon as it
    finishes means a crash costs minutes, not the whole run.
    """
    path = _checkpoint(model.split()[0].lower())
    if path.exists():
        return joblib.load(path)
    study = tune_model(model, df, cols, n_trials, folds)
    joblib.dump(study, path)
    return study


def run() -> dict:
    """Tune three model families, estimate tuning optimism for the best, write params, figures and ``tune.json``."""
    df = P.load_train()
    cols = F.feature_set("+attitudes", df)
    folds = make_folds(df, TUNE_FOLDS, C.SEED)
    # The three searches are independent, so they run in parallel; each study checkpoints itself as it finishes.
    started = time.perf_counter()
    results = Parallel(n_jobs=len(TRIALS))(
        delayed(load_or_tune)(model, df, cols, n_trials, folds) for model, n_trials in TRIALS.items()
    )
    studies = dict(zip(TRIALS, results, strict=True))
    summary = {}
    for model, best in studies.items():
        base_loss, base_auc = cv_score(model, df, cols, {}, folds)
        summary[model] = {
            "best_log_loss": round(best.best_value, 5),
            "best_auc": round(best.best_trial.user_attrs["auc"], 5),
            "default_log_loss": round(base_loss, 5),
            "default_auc": round(base_auc, 5),
            "best_params": best.best_trial.params,
            "trials": len(best.trials),
            "pruned": sum(t.state == optuna.trial.TrialState.PRUNED for t in best.trials),
        }
    print(f"[tune] {len(TRIALS)} searches finished in {(time.perf_counter() - started) / 60:.1f} min", flush=True)
    winner = min(FINAL_CANDIDATES, key=lambda m: summary[m]["best_log_loss"])
    summary["elastic_net_gap_log_loss"] = round(
        summary["Logistic (elastic net)"]["best_log_loss"] - summary[winner]["best_log_loss"], 5
    )
    BEST_PARAMS.write_text(json.dumps({m: summary[m]["best_params"] for m in TRIALS} | {"winner": winner}, indent=2))

    nested = nested_cv(winner, df, cols)
    summary["nested"] = {
        "model": winner,
        "tuned_log_loss": round(nested["tuned_loss"].mean(), 5),
        "default_log_loss": round(nested["default_loss"].mean(), 5),
        "tuned_auc": round(nested["tuned_auc"].mean(), 5),
        "default_auc": round(nested["default_auc"].mean(), 5),
        "naive_tuned_log_loss": summary[winner]["best_log_loss"],
        "optimism_log_loss": round(nested["tuned_loss"].mean() - summary[winner]["best_log_loss"], 5),
    }
    summary["winner"] = winner

    fig_history(studies)
    for model, slug in (("LightGBM", "lightgbm"), ("XGBoost", "xgboost"), ("Logistic (elastic net)", "elasticnet")):
        fig_importance(studies[model], model, slug)
    fig_slices(studies[winner], winner, winner.lower())
    fig_parallel(studies[winner], winner, winner.lower())
    fig_nested(nested, summary[winner]["best_log_loss"], winner)
    pd.concat([s.trials_dataframe().assign(model=m) for m, s in studies.items()]).to_parquet(
        C.ARTIFACTS / "tune_trials.parquet", index=False
    )
    ARTIFACT.write_text(json.dumps(summary, indent=2, default=float))
    return {"winner": winner, "nested": summary["nested"]}


if __name__ == "__main__":
    print(run())
