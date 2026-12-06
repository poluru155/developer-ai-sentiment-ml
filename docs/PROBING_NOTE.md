# What probing changed

I stress-tested my own first results before trusting them. Six checks changed what the project claims or does.

1. **Figure titles were making claims the numbers did not support.** A figure-by-figure review found titles written
   before the results existed, such as "role matters less than expected" over a chart where role moves the favorable
   share by 29 points, and "intervals overlap widely" when 7 of 20 countries' intervals excluded the overall rate.
   Titles that state a finding are now computed from the results, and a test guards the helper that draws them.
2. **A tuned linear model matched the boosted trees.** Adding a tuned elastic-net baseline on the sealed test split
   showed the algorithms tie (AUC 0.842 for both). The final model is therefore justified by exact SHAP explanations,
   not by winning, and the model card says so.
3. **Tuning looked better than it was.** Nested cross-validation scored the tuned model 0.002 log loss worse than the
   score on the tuning folds (0.482 against 0.480). The honest number is the one reported.
4. **The non-response correction was weaker than it first looked.** Observed covariates predict who answers only
   weakly (AUC 0.61), which is why weighting moves the favorable share by just 0.7 points. I added assumption-free
   bounds and a tipping-point analysis, and the slide leads with the one result that needs no assumption: among
   respondents who reached the AI section, even the worst case leaves 51% favorable.
5. **Attitude questions partly restate the outcome.** An ablation showed removing them costs 0.069 AUC. The README, model
   card and slide report the 0.757 AUC without them beside the 0.826 with them.
6. **The final stage crashed, and the cause was a real bug.** Shuffling a feature family for permutation importance
   silently turned numeric columns into text. It is fixed with a regression test, and the late-stage figure code now
   has smoke tests.
