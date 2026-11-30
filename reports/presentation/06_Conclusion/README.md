# Conclusion · three minutes

## Slide 1 · Final held-out test at 20%

Both contexts use **98 held-out subjects**, the same top-10k target CpGs, and five shared masks. The mean is fitted on training subjects. DAE inference uses the supplied normal-data weights.

| Method | 10k optimized RMSE | Gain over mean | 75k controlled RMSE | Gain over mean |
| --- | ---: | ---: | ---: | ---: |
| Training mean | 0.155154 | 0.00% | 0.155154 | 0.00% |
| PCA-KNN | 0.150498 | 3.00% | 0.150571 | 2.95% |
| Inductive SVD | **0.147455** | **4.96%** | **0.147307** | **5.06%** |
| PC ridge | 0.147687 | 4.81% | 0.147904 | 4.67% |
| DAE | 0.150361 | 3.09% | 0.150228 | 3.17% |

![Final held-out RMSE in both contexts](../07_Supplementary/figures/final_test_rmse.png)

SVD leads with **0.147455** at 10k and **0.147307** at 75k, reductions of **4.96%** and **5.06%** versus the matched mean. PC ridge was the nearest alternative. SVD-minus-ridge differences were **−0.000231 (95% interval [−0.000278, −0.000181])** at 10k and **−0.000597 (95% interval [−0.000770, −0.000458])** at 75k. The intervals are paired by subject and conditional on the fitted models. The point differences are small on the beta scale. [Final-test metrics](../07_Supplementary/tables/final_test_comparison.csv) · [Paired figure](../07_Supplementary/figures/final_test_paired.pdf)

## Independent validation reference

Both columns pool five shared masks at 20% missingness on the **same 99 subjects and top-10k targets**. Each row uses its frozen settings for that input context. [Selected settings and full metrics](../07_Supplementary/tables/selected_configurations.csv)

| Method | 10k optimized RMSE | 10k gain over mean | 75k controlled RMSE | 75k gain over mean |
| --- | ---: | ---: | ---: | ---: |
| Training mean | 0.157790 | 0.00% | 0.157790 | 0.00% |
| PCA-KNN | 0.151819 | 3.78% | 0.151822 | 3.78% |
| Inductive SVD | **0.148221** | **6.06%** | **0.148156** | **6.11%** |
| PC ridge | 0.148569 | 5.84% | 0.148802 | 5.70% |
| DAE | 0.151454 | 4.02% | 0.151299 | 4.11% |

![Optimized validation RMSE](../07_Supplementary/figures/01_optimized_rmse.png)

SVD had the lowest observed RMSE and PC ridge was the nearest alternative. The SVD-minus-ridge difference was **−0.000348** at 10k (paired 95% interval **[−0.000412, −0.000288]**) and **−0.000646** at 75k (**[−0.000771, −0.000528]**). These are small differences on this validation cohort. Intervals condition on the fitted models and exclude training, model-selection, and between-cohort uncertainty. [Paired intervals](../07_Supplementary/figures/08_paired_intervals.pdf)

## Slide 2 · What did both analyses show?

**Shared structure.** At the full PCA context, ten PCs explain **29.86%** of original variance versus **2.61%** after shuffling, yet **354 PCs** are needed to reach 90% in the originals. The leading directions capture strong shared variation alongside a long tail. Age associations with leading directions were exploratory and can reflect other biological or technical factors. [PCA control](../01_PCA/figures/05_original_vs_shuffled.pdf)

**Variance and reconstruction answer different questions.** The first 10 PCs increase from **14.22%** at 10k to **25.39%** at 75k. The shift from 10k to 75k gives little additional predictive benefit for the frozen settings. The absolute RMSE change is at most **0.000233** across these models, and the paired intervals for KNN, SVD, and DAE include zero. The PC ridge 75k result is slightly worse. The contrast allows settings selected separately at each context, so it is a configuration comparison. Global variance measures the whole profile and does not identify which values best predict individual hidden targets. [Validation context differences](../07_Supplementary/figures/04_context_difference.pdf) On the held-out test, absolute changes likewise stayed at or below **0.000217**. The 75k-minus-10k paired intervals for KNN, SVD, and DAE included zero. [Test context differences](../07_Supplementary/tables/final_test_context_differences.csv)

**Robustness and negative controls.** All four models improve on the matching mean from 10% through 50% masking in the optimized context. At 50%, SVD retains a **5.79%** reduction. On shuffled 20% validation, improvements are negative for PCA-KNN (**−1.11%**), SVD (**−0.59%**), PC ridge (**−0.49%**), and DAE (**−0.30%**). The PCA control shows that alignment concentrates covariance, and the imputation control shows that disrupting alignment removes predictive gains. Together these are evidence of useful cross-CpG structure in the evaluated cohort. [Missingness plot](../07_Supplementary/figures/06_missingness.pdf) · [Matched controls](../07_Supplementary/figures/07_negative_controls.pdf)

The PCA and shuffled-control analyses remain training-only and independent validation, respectively. The held-out results above use normal-data fits and the frozen test protocol. [Audit](../07_Supplementary/AUDIT.md)

## Speaking cues

- **0:00–1:00.** Show the held-out panel, name the common target task, and give SVD versus the mean. Quantify the small gap to PC ridge and describe the interval as conditional.
- **1:00–2:00.** Contrast the stronger leading variance in 75k PCA with the small masked-RMSE changes. Explain why variance and prediction are different objectives.
- **2:00–3:00.** Connect the training PCA shuffle and the validation imputation shuffle. Keep the two controls separate from held-out scoring. Close with the scope of this single cohort and mask design.
