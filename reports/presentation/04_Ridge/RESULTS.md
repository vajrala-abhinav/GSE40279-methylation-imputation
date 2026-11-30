# PC ridge results

| Context | Frozen setting | Three-fold selection RMSE | Five-fold confirmation RMSE | Validation RMSE at 20% | Gain over mean |
| --- | --- | ---: | ---: | ---: | ---: |
| 10k optimized | 50 PCs, ridge 0.01 | 0.147481 | 0.147156 | 0.148569 | 5.84% |
| 75k controlled | 50 PCs, ridge 0.1 | 0.147629 | 0.147359 | 0.148802 | 5.70% |

Validation rows use the same top-10k targets and five masks at 20%. The paired 75k-minus-10k RMSE difference is **+0.000233** (95% subject-bootstrap interval **[+0.000091, +0.000380]**), conditional on the frozen models.

At 20% on the original 10k context, MAE was **0.104925**, signed bias was **+0.001477**, and median CpG-wise R² was **0.0560**.

| Optimized context masking rate | Model RMSE | Matched mean RMSE | RMSE reduction |
| --- | ---: | ---: | ---: |
| 10% | 0.148409 | 0.157935 | 6.03% |
| 20% | 0.148569 | 0.157790 | 5.84% |
| 25% | 0.148628 | 0.157641 | 5.72% |
| 50% | 0.150337 | 0.157512 | 4.56% |

At 20% on shuffled data the 10k model scored **0.158137** versus a shuffled training mean of **0.157364**, a **-0.49%** reduction. The normal-data gain was **5.84%**. The comparison uses the matching mean under each condition.

[All validation results](tables/validation_all_conditions.csv) · [Validation plot PDF](figures/02_validation.pdf) · [Cross-method contrasts](../07_Supplementary/tables/paired_validation_all.csv)
