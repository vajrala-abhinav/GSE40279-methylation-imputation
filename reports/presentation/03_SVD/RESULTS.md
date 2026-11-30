# Inductive SVD results

| Context | Frozen setting | Three-fold selection RMSE | Five-fold confirmation RMSE | Validation RMSE at 20% | Gain over mean |
| --- | --- | ---: | ---: | ---: | ---: |
| 75k controlled | Rank 100, ridge 0.03 | 0.147215 | 0.146845 | 0.148156 | 6.11% |
| 10k optimized | Rank 50, ridge 0.03 | 0.147235 | 0.146877 | 0.148221 | 6.06% |

Validation rows use the same top-10k targets and five masks at 20%. The paired 75k-minus-10k RMSE difference is **-0.000065** (95% subject-bootstrap interval **[-0.000189, +0.000074]**), conditional on the frozen models.

At 20% on the original 10k context, MAE was **0.103887**, signed bias was **+0.000954**, and median CpG-wise R² was **0.0582**.

| Optimized context masking rate | Model RMSE | Matched mean RMSE | RMSE reduction |
| --- | ---: | ---: | ---: |
| 10% | 0.148270 | 0.157935 | 6.12% |
| 20% | 0.148221 | 0.157790 | 6.06% |
| 25% | 0.148116 | 0.157641 | 6.04% |
| 50% | 0.148386 | 0.157512 | 5.79% |

At 20% on shuffled data the 10k model scored **0.158296** versus a shuffled training mean of **0.157364**, a **-0.59%** reduction. The normal-data gain was **6.06%**. The comparison uses the matching mean under each condition.

[All validation results](tables/validation_all_conditions.csv) · [Validation plot PDF](figures/02_validation.pdf) · [Cross-method contrasts](../07_Supplementary/tables/paired_validation_all.csv)
