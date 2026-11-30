# DAE optimization

The compact candidate used width 32, bottleneck 12, dropout 0.15, and weight decay 0.001. The alternative used width 40, bottleneck 20, dropout 0.25, and weight decay 0.003. The training cap was 45 epochs, with learning rate 0.001 and batch size 24. These settings varied jointly, so the tuning curves describe the full candidates.

The DAE used the same three outer training folds, target rankings, and mask seeds as the CPU tuning run. A seeded inner split within each outer training set chose an epoch count. Each candidate then refit on the outer training set before outer-fold scoring. Architecture selection used pooled outer-fold RMSE separately for 10k and 75k. Both selected the alternative and refit for 20 epochs, the median selected epoch in each context. Five-fold confirmation applies to the CPU methods.

**Selected 10k setting.** Width 40, bottleneck 20, 20 epochs. Three-fold pooled RMSE **0.149941**.

**Selected 75k setting.** Width 40, bottleneck 20, 20 epochs. Three-fold pooled RMSE **0.150022**.

[Full tuning grid](tables/tuning_results.csv) · [Individual folds](tables/cv_fold_results.csv) · [Tuning plot PDF](figures/01_tuning.pdf)
