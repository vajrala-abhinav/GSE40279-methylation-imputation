# Inductive SVD optimization

The grid crossed ranks 5, 10, 20, 50, and 100 with ridge penalties 0.001, 0.03, and 0.3. In each age-balanced training fold, the feature ranking, centering, and loadings came from the fitting subjects. Scoring used the shared fold-specific 10k targets and 20% masks. A bounded rule favored simpler settings for negligible paired CV differences. The frozen settings were confirmed using five folds of the same training cohort.

The tuning curve plots the best penalty tested at each rank. The chosen 10k rank was 50 and the chosen 75k rank was 100, both with penalty 0.03. A higher rank at 75k is a setting change within this comparison, so the validation difference describes each frozen configuration.

**Selected 10k setting.** Rank 50, ridge 0.03. Three-fold pooled RMSE **0.147235**.

**Selected 75k setting.** Rank 100, ridge 0.03. Three-fold pooled RMSE **0.147215**.

[Full tuning grid](tables/tuning_results.csv) · [Individual folds](tables/cv_fold_results.csv) · [Tuning plot PDF](figures/01_tuning.pdf)
