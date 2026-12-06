# Methods

Every choice below is made for a stated reason. Where a choice could have gone the other way, the alternative is named.

## 1. Question and framing

The survey reports that favorable views of AI tools fell from over 70% (2023, 2024) to about 60% (2025) while use
rose. This project asks four things of the 2026 data:

1. **What predicts a developer's sentiment toward AI tools, and how well?** (supervised ML, sections 4 to 7)
2. **Is the headline favorable share trustworthy, given who answered?** (selection bias, section 3)
3. **Do the strong associations survive adjustment, and which could be causal?** (section 8)
4. **Are there distinct kinds of developer?** (segmentation, section 9)

The data is a single cross-section, so it cannot show *change over time*. A pattern across people (heavier users are
more favorable) can coexist with a trend over years (average favorability falling as use spreads). Section 8 spells out
what each analysis can and cannot say.

## 2. Data discipline

* **Cleaning never sees the target.** Imputation, scaling and encoding are fitted inside scikit-learn pipelines, so
  cross-validation fits them on training folds only. A test asserts that changing a held-out row cannot change what the
  preprocessor learned.
* **The test split is sealed.** Carved off once (20%, stratified on the 5-level target, fixed seed) and opened once, in the
  final-evaluation stage. All model selection, tuning and interpretation use the training split only.
* **Two preprocessing pipelines**, because families want different inputs: one-hot with scaling and median imputation
  plus missing-indicators for linear, neural and kernel models; ordinal codes with native missing handling for tree
  boosters. LightGBM additionally uses its native categorical splits.

## 3. Selection bias (non-response)

Only 46.7% of respondents answered the sentiment question, and answering depends on who you are. A favorable share
computed on answerers describes answerers.

* **Propensity model.** P(answered | age, country, coding role, employment) on every cleaned row. Only covariates
  asked of essentially everyone qualify. Three model families are compared on cross-validated log loss and calibration.
* **Inverse-probability weighting (IPW)**, stabilised and trimmed, with a bootstrap CI that refits the propensity model
  inside every resample. Overlap and effective sample size are reported.
* **Positivity.** Respondents with no country have a response probability of exactly zero, so weights cannot represent
  them. They are excluded from the weighted population and handled only by bounds.
* **How much weighting can do.** The propensity models reach only AUC 0.61, so observed covariates explain little of
  who answers. Small weights, and a small shift in the estimate, follow from that.
* **Limits.** IPW corrects for *observed* covariates only. A tipping-point analysis asks how different non-responders
  would have to be, and worst-case (Manski) bounds give the range with no assumptions.

## 4. Candidate models and why these

Ten algorithms from six families, on the binary target "favorable":

| Family | Models | Why included |
|---|---|---|
| Baseline | Prior (always predict the base rate) | the floor any model must clear |
| Linear | L2 logistic, elastic-net logistic | interpretable, strong on additive signal |
| Bagging | Random forest, Extra trees | variance reduction, little tuning |
| Boosting | HistGradientBoosting, XGBoost, LightGBM | usually best on tabular data |
| Neural | MLP | a different inductive bias |
| Ensemble | Stacked ensemble (logistic, LightGBM, XGBoost, MLP, blended by logistic regression) | tests whether diversity helps |

The five-level scale is also modelled as an **ordered** outcome (Frank and Hall, 2001): K-1 binary models of
P(y > k), differenced into class probabilities after forcing the cumulative probabilities to be non-increasing. It is
compared with a plain five-class model to show what the ordering is worth.

## 5. Comparing models fairly

* **Identical folds.** 5x2 repeated stratified cross-validation, the same ten folds for every model, so differences are
  paired.
* **Corrected resampled t-test** (Nadeau and Bengio, 2003). Overlapping training sets make folds dependent, so a plain
  paired t-test understates variance and calls noise "significant". The correction inflates the variance by
  (1/k + n_test/n_train).
* **Holm adjustment** across all pairwise comparisons controls the family-wise error rate.
* **Practical equivalence.** A tiny difference can be statistically significant. A difference below one AUC point
  (`PRACTICAL_MARGIN_AUC = 0.01`) is treated as practically equivalent.
* **Metrics.** ROC AUC (ranking), log loss and Brier score (probability quality, proper scoring rules), expected
  calibration error with equal-count bins. For the ordinal task: quadratic weighted kappa and MAE.

## 6. Tuning

Bayesian optimisation (Optuna TPE, median pruner) minimising 5-fold **log loss**, for LightGBM, XGBoost and elastic net.

* Log loss is a proper scoring rule: unlike accuracy or AUC it rewards honest probabilities, which a survey estimate
  needs.
* **Nested cross-validation** re-runs the entire tuning procedure inside each outer fold and scores on rows the tuner
  never saw, to measure how optimistic the tuned score on the tuning folds is.
* Each finished study is checkpointed to disk, so a late failure cannot discard hours of search.
* **Final-model rule.** Interpretation uses exact TreeSHAP, so the final model is the better tuned *booster*. Tuned
  elastic net and the default stacked ensemble are scored on the test split as equal-footing baselines, so the choice
  can be judged.

## 7. Final evaluation

All of the following use the training split, then the test split is read once:

1. Refit the tuned booster on the full training split.
2. **Calibrate** with isotonic regression learned from *out-of-fold training predictions*, so the test set never
   influences it.
3. Choose the decision threshold on those same predictions (maximising balanced accuracy).
4. On the test split: metrics with 1,000-resample bootstrap CIs, paired baselines, subgroup AUC and calibration gap,
   permutation importance (single features and whole families), and decision-curve net benefit.

## 8. Interpretation and causal reading

* **SHAP** (TreeExplainer) on a training sample: global importance, direction, dependence, interactions and two worked
  examples. Cross-checked against partial dependence and ICE curves. SHAP describes the *model*, not the world.
* **Observational effects.** Two exposures (the employer expects or measures AI use; heavy daily use) are studied with
  cross-fitted doubly robust AIPW against naive, regression and IPW estimates. Confounders are pre-treatment context
  only; attitudes and job satisfaction are excluded because they may be consequences of the exposure.
* **Credibility checks.** Overlap and covariate balance, trimming sensitivity, E-values for unmeasured confounding,
  negative-control outcomes, a permuted-exposure placebo, and a calibration test for treatment-effect heterogeneity.
* **What this cannot do.** Sentiment and usage are measured at the same time in the same survey. Reverse causation
  (people who like AI use it more) cannot be excluded, and the reports say so.

## 9. Segmentation

Clustering uses usage, policy and attitude features **without sentiment**, so sentiment becomes an independent
validation of the segments. The pipeline is one-hot encoding, truncated SVD (an MCA-like embedding for categorical data),
then KMeans, Gaussian mixture and Ward agglomerative clustering compared over k = 2 to 9 by silhouette, Davies-Bouldin,
BIC and bootstrap stability (Jaccard and adjusted Rand index). The choice of k follows a rule written down before looking
at the outcome.

## 10. Reproducibility

* Every random choice is seeded from `config.SEED`; the split is deterministic and tested.
* `python -m devsurvey all` runs the full pipeline in dependency order; `make test` runs the suite.
* Every figure is written by a small named function through one helper, `viz.save`, which adds a method note and the
  data source. Figure titles that state a finding are computed from the results.

## References

* Frank, E. and Hall, M. (2001). A simple approach to ordinal classification. *ECML*.
* Nadeau, C. and Bengio, Y. (2003). Inference for the generalization error. *Machine Learning* 52.
* Lundberg, S. and Lee, S. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
* Chernozhukov, V. et al. (2018). Double/debiased machine learning for treatment and structural parameters. *Econometrics Journal*.
* VanderWeele, T. and Ding, P. (2017). Sensitivity analysis in observational research: the E-value. *Annals of Internal Medicine*.
* Manski, C. (1989). Anatomy of the selection problem. *Journal of Human Resources*.
* Akiba, T. et al. (2019). Optuna: a next-generation hyperparameter optimisation framework. *KDD*.
