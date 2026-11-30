# PCA results

## Key numerical results

Percentages below are cumulative explained variance on **original** profiles. The last four columns are the minimum number of PCs required for each threshold. [Original and shuffled numerical summary](tables/variance_summary.csv)

| Context (CpGs) | First 10 | First 20 | First 50 | First 100 | PCs for 50% | PCs for 75% | PCs for 90% | PCs for 95% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10k (10,000) | 14.22% | 18.53% | 28.82% | 42.93% | 129 | 257 | 362 | 405 |
| 75k (75,000) | 25.39% | 29.83% | 39.43% | 51.29% | 94 | 238 | 357 | 404 |
| Half (235,021) | 29.47% | 34.18% | 43.37% | 54.35% | 79 | 230 | 354 | 403 |
| Full (470,043) | 29.86% | 34.68% | 43.74% | 54.51% | 78 | 230 | 354 | 403 |

**Shuffling preserves CpG-wise variability and disperses it across more PCs.** The first 10 explain 3.59%, 2.83%, 2.64%, and 2.61% in the four shuffled contexts. In the full context, the number needed for 50% rises from 78 to 212 after shuffling. This supports the presence of shared cross-CpG covariance. The original full context retains only 54.51% by PC100, which leaves substantial variation beyond the leading directions. [Control figure](figures/05_original_vs_shuffled.png)

**Age associations move across PCs.** Among the first 10 PCs, the largest absolute age association at 10k was with PC1 (Pearson (r = -0.406), Spearman (ρ = -0.417)). At 75k it was with PC2 ((r = 0.422), (ρ = 0.433)). The PC1–PC2 views show overlapping recorded-sex groups (236 female, 223 male). The associations and sex overlay are descriptive and unadjusted. [All age correlations](tables/age_pc_correlations.csv) · [Sex score plot](figures/04_scores_by_sex.png)

## Interpretation for the imputation study

| Method | Connection |
| --- | --- |
| KNN / PCA-KNN | Shared directions can organize distances between subjects. Keeping only leading PCs can suppress differences relevant to individual CpGs. |
| Inductive SVD | The leading linear structure motivates low-rank reconstruction. The long tail makes rank a trade-off to evaluate with masked-cell validation. |
| PC ridge | The existing model uses PC coordinates as inputs to a supervised predictor. High explained variance does not imply that a component predicts a particular missing CpG well. |
| Denoising autoencoder | A nonlinear bottleneck can model structure beyond PCA. Its value for reconstruction must be measured using the same held-out masks. |

**Limits.** These are in-sample spectra for one cohort and one deterministic shuffle, so the shuffle gap is descriptive rather than a permutation-test p-value. Age trends can covary with cell composition or technical and demographic factors. The 458-PC ceiling follows from the training sample size. These spectra describe profile variance and do not measure imputation performance or identify an optimal prediction rank.
