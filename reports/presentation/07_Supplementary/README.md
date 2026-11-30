# Supplementary comparisons

The **independent validation** plots use the same top-10k targets across methods. The **CPU screening** plot uses fold-specific targets and three-fold out-of-fold scores. Negative-control gains are relative to the separately fitted mean for the corresponding condition.

| Comparison | PNG | PDF | Data |
| --- | --- | --- | --- |
| Optimized 10k RMSE | [PNG](figures/01_optimized_rmse.png) | [PDF](figures/01_optimized_rmse.pdf) | [CSV](tables/01_optimized_rmse.csv) |
| Improvement over mean | [PNG](figures/02_improvement.png) | [PDF](figures/02_improvement.pdf) | [CSV](tables/02_improvement.csv) |
| Controlled 75k RMSE | [PNG](figures/03_controlled_75k.png) | [PDF](figures/03_controlled_75k.pdf) | [CSV](tables/03_controlled_75k.csv) |
| Paired 75k-versus-10k RMSE | [PNG](figures/04_context_difference.png) | [PDF](figures/04_context_difference.pdf) | [CSV](tables/04_context_difference.csv) |
| CPU four-context screening | [PNG](figures/05_cpu_screening.png) | [PDF](figures/05_cpu_screening.pdf) | [CSV](tables/05_cpu_screening.csv) |
| Missingness sensitivity | [PNG](figures/06_missingness.png) | [PDF](figures/06_missingness.pdf) | [CSV](tables/06_missingness.csv) |
| Original versus shuffled | [PNG](figures/07_negative_controls.png) | [PDF](figures/07_negative_controls.pdf) | [CSV](tables/07_negative_controls.csv) |
| Paired RMSE differences | [PNG](figures/08_paired_intervals.png) | [PDF](figures/08_paired_intervals.pdf) | [CSV](tables/08_paired_intervals.csv) |
| Selected settings and metrics | [PNG](figures/09_selected_models.png) | [PDF](figures/09_selected_models.pdf) | [CSV](tables/09_selected_models.csv) |

[All rates, controls, and metrics](tables/validation_all_conditions.csv) · [All pairwise validation contrasts](tables/paired_validation_all.csv) · [Compatibility audit](AUDIT.md) · [Presentation hub](../README.md)

Method colors for slides are gray for the mean (`#626A73`), blue for KNN (`#1766A5`), green for SVD (`#188052`), orange for ridge (`#BB550C`), and purple for DAE (`#7645A5`).


## Final held-out test

The final test scores 98 reserved subjects at 20% with five shared masks. Each comparison predicts the same top-10k CpGs. [Final-test report](final_test/README.md)

| Comparison | PNG | PDF | Data |
| --- | --- | --- | --- |
| Held-out RMSE | [PNG](final_test/final_test_rmse.png) | [PDF](final_test/final_test_rmse.pdf) | [CSV](final_test/comparison.csv) |
| Held-out reduction versus mean | [PNG](final_test/final_test_improvement.png) | [PDF](final_test/final_test_improvement.pdf) | [CSV](final_test/comparison.csv) |
| Held-out paired differences | [PNG](final_test/final_test_paired.png) | [PDF](final_test/final_test_paired.pdf) | [Plotted CSV](final_test/plotted_paired_comparisons.csv) |

[All paired contrasts](final_test/paired_comparisons.csv) · [Paired context differences](final_test/context_differences.csv) · [Per-seed metrics](final_test/results_by_seed.csv) · [Frozen protocol](final_test/protocol.json) · [Completion and mask hashes](final_test/completion.json)
