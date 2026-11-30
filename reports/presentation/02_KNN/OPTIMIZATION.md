# PCA-KNN optimization

The grid used k values 3, 5, 10, 20, and 40, and uniform or inverse-distance weighting. It compared observed-feature distances with PCA scores. PCA variants also examined 10, 20, and 50 dimensions and Euclidean versus cosine distances. At k = 10, the extended representation grid varied dimension and metric.

The three outer folds shared the same age-balanced training assignments and fold-specific 10k targets as the other methods. For the CPU methods, a bounded rule favored simpler settings when paired CV differences were negligible. Frozen settings were then checked in five folds using the same outer training cohort. The curve shows the best evaluated setting at each k. Use the tuning CSV for the full grid.

**Selected 10k setting.** 20 PCs, k=40, Euclidean, inverse-distance. Three-fold pooled RMSE **0.150287**.

**Selected 75k setting.** 20 PCs, k=40, Euclidean, inverse-distance. Three-fold pooled RMSE **0.150269**.

[Full tuning grid](tables/tuning_results.csv) · [Individual folds](tables/cv_fold_results.csv) · [Tuning plot PDF](figures/01_tuning.pdf)
