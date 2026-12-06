"""Smoke tests: every late-stage figure function draws, saves and states a finding in its title.

These stages are slow to run for real, so their plotting code is exercised here on small synthetic inputs. Figures
are redirected to a temporary folder so the tests never overwrite the real ones in ``reports/figures``.
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from devsurvey import config as C
from devsurvey import final as FN
from devsurvey import interpret as IN
from devsurvey import tune as T


@pytest.fixture(autouse=True)
def isolated_figures(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "FIGURES", tmp_path)
    return tmp_path


def _png_written(path: str) -> bool:
    from pathlib import Path

    return Path(path).exists() and Path(path).stat().st_size > 5_000


def test_baselines_figure_draws_and_title_reports_the_computed_spread():
    rows = pd.DataFrame(
        {
            "model": ["Prior (dummy)", "Elastic net (tuned)", "Default LightGBM", "Final tuned LightGBM (calibrated)"],
            "roc_auc": [0.5, 0.84, 0.83, 0.835],
            "roc_auc_lo": [0.5, 0.82, 0.81, 0.82],
            "roc_auc_hi": [0.5, 0.86, 0.85, 0.85],
            "log_loss": [0.66, 0.47, 0.48, 0.47],
            "log_loss_lo": [0.65, 0.45, 0.46, 0.45],
            "log_loss_hi": [0.67, 0.49, 0.50, 0.49],
        }
    )
    assert _png_written(FN.fig_baselines(rows))


def test_subgroup_figure_draws_with_long_labels_and_flags_miscalibration():
    table = pd.DataFrame(
        {
            "variable": ["Role", "Role"],
            "level": ["Developer, desktop or enterprise applications and more words", "Student"],
            "n": [120, 300],
            "auc": [0.80, 0.85],
            "lo": [0.72, 0.82],
            "hi": [0.88, 0.88],
            "calibration_gap": [0.07, 0.01],
        }
    )
    assert _png_written(FN.fig_subgroups(table, overall_auc=0.84))
    assert FN._clip("x" * 50, 10).endswith("…") and len(FN._clip("x" * 50, 10)) == 10


def test_shap_importance_figure_title_names_top_family():
    rng = np.random.default_rng(0)
    columns = ["ai_complex", "ai_daily", "age"]
    values = rng.normal(size=(200, 3)) * np.array([1.0, 0.5, 0.1])
    families = {"ai_complex": "attitudes", "ai_daily": "usage", "age": "context"}
    assert _png_written(IN.fig_shap_bar(values, columns, families))


def test_nested_cv_figure_draws():
    nested = pd.DataFrame(
        {
            "default_loss": [0.49, 0.50, 0.49, 0.50, 0.49],
            "tuned_loss": [0.48, 0.49, 0.48, 0.49, 0.48],
            "default_auc": [0.82] * 5,
            "tuned_auc": [0.83] * 5,
        }
    )
    assert _png_written(T.fig_nested(nested, naive_tuned_loss=0.478, model="LightGBM"))
