# PCA-KNN results

| Context | Frozen setting | Three-fold selection RMSE | Five-fold confirmation RMSE | Validation RMSE at 20% | Gain over mean |
| --- | --- | ---: | ---: | ---: | ---: |
| 75k controlled | 20 PCs, k=40, Euclidean, inverse-distance | 0.150269 | 0.150174 | 0.151822 | 3.78% |
| 10k optimized | 20 PCs, k=40, Euclidean, inverse-distance | 0.150287 | 0.150146 | 0.151819 | 3.78% |

Validation rows use the same top-10k targets and five masks at 20%. The paired 75k-minus-10k RMSE difference is **+0.000003** (95% subject-bootstrap interval **[-0.000135, +0.000144]**), conditional on the frozen models.

At 20% on the original 10k context, MAE was **0.108171**, signed bias was **+0.002225**, and median CpG-wise R² was **0.0243**.

| Optimized context masking rate | Model RMSE | Matched mean RMSE | RMSE reduction |
| --- | ---: | ---: | ---: |
| 10% | 0.151617 | 0.157935 | 4.00% |
| 20% | 0.151819 | 0.157790 | 3.78% |
| 25% | 0.151825 | 0.157641 | 3.69% |
| 50% | 0.152837 | 0.157512 | 2.97% |

At 20% on shuffled data the 10k model scored **0.159109** versus a shuffled training mean of **0.157364**, a **-1.11%** reduction. The normal-data gain was **3.78%**. The comparison uses the matching mean under each condition.

[All validation results](tables/validation_all_conditions.csv) · [Validation plot PDF](figures/02_validation.pdf) · [Cross-method contrasts](../07_Supplementary/tables/paired_validation_all.csv)
