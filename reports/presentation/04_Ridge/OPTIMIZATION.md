# PC ridge optimization

The grid crossed 10, 20, and 50 PC dimensions with penalties 0.01, 0.1, and 1. Each of the three age-balanced training folds fitted its own ranking, means, PCA representation, group score scales, and regression coefficients. Scoring used the common held-out targets. The CPU selection rule favored simpler settings for negligible paired CV differences. Frozen settings were checked in five folds of the same training cohort.

The curve takes the lowest evaluated RMSE at each penalty. Both contexts selected 50 PCs. The 10k penalty was 0.01 and the 75k penalty was 0.10.

**Selected 10k setting.** 50 PCs, ridge 0.01. Three-fold pooled RMSE **0.147481**.

**Selected 75k setting.** 50 PCs, ridge 0.1. Three-fold pooled RMSE **0.147629**.

[Full tuning grid](tables/tuning_results.csv) · [Individual folds](tables/cv_fold_results.csv) · [Tuning plot PDF](figures/01_tuning.pdf)
