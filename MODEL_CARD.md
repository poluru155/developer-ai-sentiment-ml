# Model card: developer sentiment toward AI tools

## Summary

A calibrated gradient-boosted classifier (LightGBM, tuned with Optuna) that estimates the probability that a Stack
Overflow Developer Survey 2026 respondent views AI tools favorably ("Somewhat" or "Very favorable"). A companion ordinal
model predicts the five-level answer.

## Intended use

* **For:** studying which survey answers go with favorable or unfavorable views, and as a worked example of careful
  survey modelling.
* **Not for:** judging, ranking or screening an individual person, hiring, or any decision that affects someone.
  Predictions describe population patterns in one survey, not individuals.

## Data

14,258 respondents who answered the sentiment question (46.7% of the 30,903 in the export). 80% train, 20% test,
stratified on the five-level answer. 49 features in four families: context (14), usage (10), organisation policy (2)
and attitudes (23). Details: [`docs/DATA.md`](docs/DATA.md).

## Performance on the sealed test split (n = 2,852)

| Metric | Value (95% bootstrap CI) |
|---|---|
| ROC AUC | 0.842 (0.828 to 0.857) |
| PR AUC | 0.883 (0.867 to 0.898) |
| Log loss | 0.470 |
| Brier score | 0.153 |
| Expected calibration error | 0.016 |
| Balanced accuracy at the chosen threshold (0.628) | 0.766 |
| Ordinal quadratic weighted kappa | 0.603 |

Calibration is isotonic regression fitted on out-of-fold training predictions. The test split played no part in
tuning, calibration or threshold choice.

### Against simpler models

| Model | AUC | Log loss |
|---|---|---|
| Do-nothing prior | 0.500 | 0.660 |
| Tuned elastic-net logistic regression | 0.842 | 0.470 |
| Default stacked ensemble | 0.843 | 0.473 |
| Default LightGBM | 0.837 | 0.477 |
| **Final tuned LightGBM, calibrated** | **0.842** | **0.470** |

All four real models fall inside each other's confidence intervals. LightGBM was kept because exact TreeSHAP
explanations are available for it, not because it won. A plain logistic regression would serve equally well.

### Nested cross-validation

Tuning improves LightGBM log loss from 0.492 to 0.482 on rows the tuner never saw. The score on the tuning folds
(0.480) is 0.002 too optimistic.

## What the model relies on

Attitudes carry most of the signal: how the respondent rates AI on complex tasks, why they avoid AI, how much they
trust its output, and daily hours of use. Removing the attitude family costs 0.069 AUC; removing usage costs 0.015,
context 0.010, organisation policy 0.001. See `fig_int_01` to `fig_int_06` and `fig_fin_07/08`.

Attitudes are measured in the same survey as sentiment and partly restate it. Without them (context, usage and
policy only) cross-validated AUC is 0.757, against 0.826 with them. The model is therefore good at describing
how views cluster, and weaker as a forecast from facts about a person's job.

## Where it is weaker

Subgroups with at least 80 test respondents (`fig_fin_06`):

* Lowest AUC: respondents aged 65 or older (0.74, n = 98), India (0.74, n = 170), students (0.75, n = 211). The
  intervals are wide and overlap the overall 0.842, so these are flags to watch, not established gaps.
* Largest calibration gap: 0.068 (predicted minus observed rate). Several small groups are off by more than five points.

## Known limits

* **Selection.** Only people who chose to answer are modelled. Weighting for observed covariates moves the favorable
  share by -0.7 points, but worst-case bounds are wide, so results rest on an assumption about non-responders.
* **Cross-section.** One survey year. The model cannot say how views change over time.
* **Self-report.** Sentiment and usage are both stated by the respondent.
* **Association.** Feature effects, including SHAP, describe the model, not causes.
* **Coverage.** The extract has 29 of the survey's 212 questions, and respondents are people who take the Stack Overflow survey.

## Reproduce

`python -m devsurvey all` rebuilds every number and figure from the raw CSV. The model file is git-ignored; it is
rebuilt by `python -m devsurvey final`.
