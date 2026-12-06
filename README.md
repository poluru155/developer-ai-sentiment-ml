# What predicts a developer's attitude toward AI tools?

[![CI](https://github.com/poluru155/developer-ai-sentiment-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/poluru155/developer-ai-sentiment-ml/actions/workflows/ci.yml)

An end-to-end machine-learning study of the **Stack Overflow Developer Survey 2026** (30,903 respondents). It
predicts whether a developer views AI tools favorably, checks whether the headline number can be trusted given who
answered, tests which associations might be causal, and finds distinct kinds of developer.

Everything is Python, seeded, tested, and reproduced by one command.

## Findings

| Question | Answer |
|---|---|
| **How well can sentiment be predicted?** | AUC **0.842** (95% CI 0.828 to 0.857) on a test split opened once; well calibrated (ECE 0.016). |
| **Does the algorithm matter?** | Barely. Eight of the ten algorithms, from elastic-net logistic regression to XGBoost, are within 0.01 AUC of the best. The data, not the model, sets the ceiling. |
| **What drives it?** | Attitudes (how AI is rated on complex tasks, why people avoid it, trust) carry most of the signal. Dropping them costs 0.069 AUC (0.826 to 0.757), against 0.015 for usage and 0.010 for context. Attitudes are measured in the same survey and partly restate sentiment, so 0.757 is the fairer number for "predict from context, usage and policy alone". |
| **Is the 62.8% favorable share biased by who answered?** | Only 46.7% answered. Reweighting for observed differences moves it by -0.7 points (62.1%). Worst-case bounds are wide (29% to 83% for everyone), so the answer rests on an assumption that non-responders resemble responders with the same covariates. Answering is hard to predict from the observed covariates (AUC 0.61), which is why weighting changes little. |
| **Do usage and sentiment link causally?** | Heavy daily use is associated with +17.5 points of favorable sentiment after adjustment (AIPW). Employer-mandated use is associated with -4.3 points. Both are cross-sectional, so reverse causation cannot be excluded. |
| **Are there developer segments?** | Five, stable under resampling (ARI 0.87), with favorable rates ranging from 41% to 76%. The cluster structure itself is weak (silhouette 0.26). |

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24904014.svg)](https://doi.org/10.5281/zenodo.24904014)

**Read it:** [web report](https://poluru155.github.io/developer-ai-sentiment-ml/) ·
[paper (PDF)](reports/paper/developer-ai-sentiment-paper.pdf) ·
[slide deck (PDF)](reports/deck/developer-ai-sentiment-deck.pdf) ·
[one-slide summary (PDF)](reports/slide/developer-ai-sentiment-slide.pdf) ·
[what probing changed](docs/PROBING_NOTE.md)

## Why this is not a routine benchmark

* **Structural versus item missingness.** `NA` means either "never shown the question" or "skipped it". They are kept
  apart, because treating them alike would invent answers.
* **Sealed test split.** The 20% test split is created once and opened once. Tuning, model choice and interpretation
  never see it.
* **Honest model comparison.** 5x2 repeated cross-validation with identical folds, the Nadeau-Bengio corrected t-test,
  Holm adjustment, and a stated margin for "practically equivalent".
* **Nested cross-validation** measures how optimistic the tuned score is (here 0.002 log loss).
* **Calibration** is learned from out-of-fold training predictions only.
* **Figure titles state only what the numbers show.** Claims in titles are computed from the results.

## Figures

79 figures are in [`reports/figures/`](reports/figures). A few of the central ones:

| | |
|---|---|
| ![Model comparison](reports/figures/fig_mod_01_auc_forest.png) | ![Baselines on the test split](reports/figures/fig_fin_05_baselines.png) |
| ![SHAP importance](reports/figures/fig_int_01_shap_importance.png) | ![Selection bounds](reports/figures/fig_sel_10_worst_case_bounds.png) |

| Prefix | Stage | Contents |
|---|---|---|
| `fig_eda_*` | exploration | funnel, missingness, sentiment by group, associations |
| `fig_sel_*` | selection bias | response propensity, weights, IPW estimate, tipping point, bounds |
| `fig_cau_*` | causal reading | overlap, balance, effects, E-values, heterogeneity |
| `fig_seg_*` | segmentation | choice of k, stability, segment profiles |
| `fig_mod_*` | model comparison | ten algorithms, ordinal study, feature ablations, learning curve |
| `fig_tun_*` | tuning | optimisation history, importances, nested CV |
| `fig_fin_*` | final evaluation | ROC, calibration, subgroups, permutation importance, decision curve |
| `fig_int_*` | interpretation | SHAP, partial dependence, interactions, worked examples |

## Run it

```bash
make setup                    # create the environment and install dependencies (uv)
# place the survey CSV at work/data/stack-overflow-survey-2026-ai.csv (see docs/DATA.md)
python -m devsurvey list      # show the stages
python -m devsurvey all       # whole pipeline, in dependency order
make test                     # test suite
make lint                     # ruff
```

Stages can be run alone, for example `python -m devsurvey final interpret`. `python -m devsurvey figures` redraws
the model-comparison figures from saved tables in seconds.

## Layout

```
src/devsurvey/
  config.py data.py features.py pipeline.py   cleaning, encodings, the sealed split
  models.py evaluate.py viz.py                model zoo, metrics and tests, plotting helpers
  eda.py selection.py causal.py segments.py   analysis stages
  compare.py tune.py final.py interpret.py    modelling stages
  report.py paper.py                          slide, web report, paper and deck (from saved results)
  __main__.py                                 CLI
tests/                                        unit and integration tests
docs/DATA.md  docs/METHODS.md                 data dictionary, methods and references
MODEL_CARD.md                                 intended use, limits, subgroup performance
artifacts/                                    result JSON and tables (model files are git-ignored)
reports/figures/                              all figures
```

## Cite

See [`CITATION.cff`](CITATION.cff). Paper: https://doi.org/10.5281/zenodo.24904014 (CC BY 4.0). Code: MIT.

## Documentation

* [`docs/DATA.md`](docs/DATA.md): every column, how it is encoded, and the cleaning audit.
* [`docs/METHODS.md`](docs/METHODS.md): each choice and the alternative that was not taken, with references.
* [`MODEL_CARD.md`](MODEL_CARD.md): what the final model is for, and where it is weaker.

## Limits

* One cross-section, so it describes differences between people and cannot show change over time.
* Association is not causation. The causal section is a credibility analysis of observational estimates, not proof.
* Respondents are self-selected survey takers. The weighting corrects only for the covariates observed.
* The extract has 29 of the survey's 212 questions, so unmeasured factors limit both prediction and adjustment.

## Data and licence

The survey is published by Stack Overflow under the Open Database Licence. The raw file is not redistributed here;
see [`docs/DATA.md`](docs/DATA.md) for how to obtain it. Code is released under the MIT licence.
