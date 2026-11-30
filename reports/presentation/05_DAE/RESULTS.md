# DAE results

| Context | Frozen setting | Three-fold selection RMSE | Five-fold confirmation RMSE | Validation RMSE at 20% | Gain over mean |
| --- | --- | ---: | ---: | ---: | ---: |
| 75k controlled | Width 40, bottleneck 20, 20 epochs | 0.150022 | — | 0.151299 | 4.11% |
| 10k optimized | Width 40, bottleneck 20, 20 epochs | 0.149941 | — | 0.151454 | 4.02% |

Validation rows use the same top-10k targets and five masks at 20%. The paired 75k-minus-10k RMSE difference is **-0.000155** (95% subject-bootstrap interval **[-0.000328, +0.000016]**), conditional on the frozen models.

At 20% on the original 10k context, MAE was **0.107432**, signed bias was **+0.002507**, and median CpG-wise R² was **0.0209**.

| Optimized context masking rate | Model RMSE | Matched mean RMSE | RMSE reduction |
| --- | ---: | ---: | ---: |
| 10% | 0.151594 | 0.157935 | 4.01% |
| 20% | 0.151454 | 0.157790 | 4.02% |
| 25% | 0.151309 | 0.157641 | 4.02% |
| 50% | 0.151109 | 0.157512 | 4.07% |

At 20% on shuffled data the 10k model scored **0.157834** versus a shuffled training mean of **0.157364**, a **-0.30%** reduction. The normal-data gain was **4.02%**. The comparison uses the matching mean under each condition.

[All validation results](tables/validation_all_conditions.csv) · [Validation plot PDF](figures/02_validation.pdf) · [Cross-method contrasts](../07_Supplementary/tables/paired_validation_all.csv)
