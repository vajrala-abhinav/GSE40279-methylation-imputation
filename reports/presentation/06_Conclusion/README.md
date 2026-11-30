# Conclusion · three minutes

## Slide 1 · Best observed accuracy on independent validation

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

**Variance and reconstruction answer different questions.** The first 10 PCs increase from **14.22%** at 10k to **25.39%** at 75k. The shift from 10k to 75k gives little additional predictive benefit for the frozen settings. The absolute RMSE change is at most **0.000233** across these models, and the paired intervals for KNN, SVD, and DAE include zero. The PC ridge 75k result is slightly worse. The contrast allows settings selected separately at each context, so it is a configuration comparison. Global variance measures the whole profile and does not identify which values best predict individual hidden targets. [Context differences](../07_Supplementary/figures/04_context_difference.pdf)

**Robustness and negative controls.** All four models improve on the matching mean from 10% through 50% masking in the optimized context. At 50%, SVD retains a **5.79%** reduction. On shuffled 20% validation, improvements are negative for PCA-KNN (**−1.11%**), SVD (**−0.59%**), PC ridge (**−0.49%**), and DAE (**−0.30%**). The PCA control shows that alignment concentrates covariance, and the imputation control shows that disrupting alignment removes predictive gains. Together these are evidence of useful cross-CpG structure in the evaluated cohort. [Missingness plot](../07_Supplementary/figures/06_missingness.pdf) · [Matched controls](../07_Supplementary/figures/07_negative_controls.pdf)

The final 98-subject evaluation is pending the two fitted DAE checkpoints. All performance numbers here refer to independent validation. [Final-test status](../07_Supplementary/AUDIT.md)

## Speaking cues

- **0:00–1:00.** State the common target task and highlight SVD versus the mean. Quantify the small gap to PC ridge and describe the interval as conditional.
- **1:00–2:00.** Contrast the stronger leading variance in 75k PCA with the small masked-RMSE changes. Explain why variance and prediction are different objectives.
- **2:00–3:00.** Connect the two shuffled controls and name the validation boundary. Close with the scope of the evidence and what the held-out test will check when the checkpoints are available.
