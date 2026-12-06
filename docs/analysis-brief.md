# Analysis brief (read this first)

Project: **What drives developer sentiment toward AI tools** (Stack Overflow Developer Survey 2026 extract, 30,903
respondents x 29 questions). Python 3.12, package `devsurvey` in `src/devsurvey/`, virtualenv at `.venv/`.
Run anything with `.venv/bin/python` from the project root. Tests: `.venv/bin/python -m pytest tests -q`.

## The data in one paragraph
Only respondents who reached the AI section have AI answers (`in_ai_branch`, 17,464). `AISentiment` was answered by
14,428 (46.7% of all). After dropping "Not sure" (170) the modeling frame has 14,258 rows: 11,406 train, 2,852 test
(sealed). Target: `sentiment_5` (1 very unfavorable ... 5 very favorable) and `favorable` (1 if 4 or 5, 62.8% of
modelled respondents). The raw export marks missing with the string "NA". A naive favorable share is computed on
people who chose to answer, which is NOT the same as the share among all developers: that **base** problem is a core
theme. Read `src/devsurvey/config.py`, `data.py`, `features.py`, `pipeline.py` and `viz.py` before writing code.

## Ready-made helpers (do NOT modify these files; import them)
- `pipeline.load_clean()` all 30,903 cleaned rows. `pipeline.load_train()` training frame (11,406 rows).
- `pipeline.load_split()` returns (train, test). **Never touch `test`. Only the final-evaluation stage opens it.**
- `features.feature_set(name, df)` names: context, +usage, +org_policy, +attitudes. `features.family_columns(df)`.
- `features.tree_preprocessor(df, cols)`, `features.linear_preprocessor(df, cols)`, `features.design_matrix`.
- `evaluate.*` metrics, `bootstrap_ci`, `corrected_resampled_ttest`, `holm_adjust`.
- `viz.save(fig, "fig_<area>_<nn>_<slug>", subtitle=...)` writes `reports/figures/*.png`. `viz.wilson_ci`, palette
  constants (BLUE, ORANGE, GREEN, RED, PURPLE, TEAL, GREY, SENTIMENT_COLORS) and `apply_style()`.

## Deliverable contract for your module
1. One file `src/devsurvey/<module>.py` with `def run() -> dict` (writes everything, returns the key numbers) and a
   `if __name__ == "__main__": print(run())` so `.venv/bin/python -m devsurvey.<module>` works. Runtime under ~4 min.
2. Figures: **save through `viz.save`**, names `fig_<area>_<nn>_<slug>`. Every figure must have: a title that states
   the finding (not just the topic), labelled axes with units, confidence intervals or counts where a rate is shown,
   a readable legend, and the shared palette. No default matplotlib look, no overlapping text, no clipped labels.
3. Results: write `artifacts/<module>.json` (plain numbers and short strings, rounded sensibly) for the report to read.
4. Tests: `tests/test_<module>.py` with real assertions on logic (known-answer checks on synthetic data, invariants),
   not tests that only run the code. Keep each test under a few seconds. All tests must pass.
5. Quality: type hints, docstrings that explain *why*, no magic numbers (name them), seeds from `config.SEED`,
   no printing of giant frames. Do not edit files you do not own. Do not add dependencies (the venv has pandas,
   numpy, scipy, scikit-learn, statsmodels, matplotlib, seaborn, lightgbm, xgboost, shap, optuna).
6. Honesty: report what the data shows, including null results and limitations. Observational survey data cannot
   prove causation; say so in the artifact JSON `caveats` list.
7. Before finishing, open 2-3 of your key PNGs with the Read tool and fix visible defects (overlap, clipping,
   unreadable ticks, misleading axes), then re-run. Finally run your tests and `ruff check src/devsurvey/<module>.py`.

Return ONLY a compact JSON object: `{"module": ..., "figures": [names], "key_findings": [<=6 short strings],
"artifact": "artifacts/<module>.json", "tests": "<n> passed", "caveats": [...]}`. No other text.

## Code quality bar (non-negotiable)
- **Module docstring** at the top: what the module answers, the method in 3-6 sentences, and the main assumptions.
- **Every public function**: a docstring with a one-line summary, then *why* this approach (not a restatement of the
  code), parameters and returns when not obvious. Comments explain intent, statistics and trade-offs, never narrate the
  syntax. Keep functions short and single-purpose; split long `run()` bodies into named steps.
- **Names over comments**: constants for every threshold (`MIN_OVERLAP = 0.02`), descriptive variables, no one-letter
  names outside tiny maths helpers. No dead code, no commented-out code, no leftover prints.
- **Typed** signatures, `from __future__ import annotations`, small dataclasses for structured results.
- **Statistics done properly**: say what the interval is (Wilson, bootstrap, influence-function), use seeded RNGs,
  correct for multiple comparisons where you test many things (`evaluate.holm_adjust`), report effect sizes with CIs
  and not only p-values.
- **Figures** are part of the code: one small function per figure, shared helpers for repeated patterns, explicit
  `figsize`, and labels that a stranger can read without the surrounding text.
- `ruff check` must be clean (line length 110). Tests must be meaningful and fast.
