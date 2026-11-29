# GSE40279 CPU execution report

The CPU experiments ran on the official GSE40279 matrix in Codex Cloud on November 28, 2026. The pipeline verified the frozen 459/99/98 subject split, recomputed the full-training ranking, and checked the official source and artifact hashes. The CPU models used the 459 training subjects and the 99 independent validation subjects. Final-test evaluation and the denoising autoencoder remain future work.

## Three-fold feature-scale screening

| Method | 10k | 75k | 50% | Full |
| --- | ---: | ---: | ---: | ---: |
| Training mean | 0.155256 | 0.155256 | 0.155256 | 0.155256 |
| PCA-KNN | 0.154299 | 0.154640 | 0.154962 | 0.155009 |
| Inductive SVD | 0.147329 | 0.148015 | 0.148510 | 0.148617 |
| PC ridge | 0.147874 | 0.148140 | 0.148551 | 0.148639 |

All values are pooled out-of-fold RMSE on fold-specific top-10k targets. The 50% and Full contexts used all prescribed columns. Fold identities and rankings are saved with the run. All trainable methods advanced both 10k and 75k to tuning.

## Selected configurations and independent validation

| Optimized method | Settings at 10k CpGs | Three-fold selection RMSE | Five-fold confirmation RMSE | Validation RMSE at 20% | Improvement over mean |
| --- | --- | ---: | ---: | ---: | ---: |
| Training mean | Training target means | 0.155256 | 0.155200 | 0.157790 | 0.00% |
| PCA-KNN | 20 PCs, k=40, Euclidean, inverse distance | 0.150287 | 0.150146 | 0.151819 | 3.78% |
| Inductive SVD | Rank 50, ridge penalty 0.03 | 0.147235 | 0.146877 | 0.148221 | 6.06% |
| PC ridge | 50 PCs, ridge penalty 0.01 | 0.147481 | 0.147156 | 0.148569 | 5.84% |

| Controlled 75k context | Settings | Five-fold confirmation RMSE | Validation RMSE at 20% |
| --- | --- | ---: | ---: |
| Training mean | Training target means | 0.155200 | 0.157790 |
| PCA-KNN | 20 PCs, k=40, Euclidean, inverse distance | 0.150174 | 0.151822 |
| Inductive SVD | Rank 100, ridge penalty 0.03 | 0.146845 | 0.148156 |
| PC ridge | 50 PCs, ridge penalty 0.10 | 0.147359 | 0.148802 |

Both validation comparisons used the same 10k targets and five masks. The optimized SVD had the lowest observed RMSE among the optimized methods. Its validation RMSE was 0.000348 lower than optimized PC ridge, with a conditional paired 95% bootstrap interval for the SVD-minus-ridge difference of [−0.000412, −0.000288]. This is a small difference on this validation cohort. The 75k configuration is preserved as a separate controlled comparison. CV selection, five-fold confirmation, and independent validation use distinct fold instances or panels, so their absolute RMSE values describe their own designs.

## Missingness sensitivity

| Optimized method | 10% RMSE | 20% RMSE | 25% RMSE | 50% RMSE |
| --- | ---: | ---: | ---: | ---: |
| Training mean | 0.157935 | 0.157790 | 0.157641 | 0.157512 |
| PCA-KNN | 0.151617 | 0.151819 | 0.151825 | 0.152837 |
| Inductive SVD | 0.148270 | 0.148221 | 0.148116 | 0.148386 |
| PC ridge | 0.148409 | 0.148569 | 0.148628 | 0.150337 |

Every rate used the same fixed configurations and five paired validation masks. At 50% masking, improvements over the matching mean were 2.97% for PCA-KNN, 5.79% for SVD, and 4.56% for PC ridge.

## Shuffled data at 20%

| Optimized method | Normal RMSE | Normal improvement | Shuffled RMSE | Shuffled improvement |
| --- | ---: | ---: | ---: | ---: |
| Training mean | 0.157790 | 0.00% | 0.157364 | 0.00% |
| PCA-KNN | 0.151819 | 3.78% | 0.159109 | −1.11% |
| Inductive SVD | 0.148221 | 6.06% | 0.158296 | −0.59% |
| PC ridge | 0.148569 | 5.84% | 0.158137 | −0.49% |

Each model was refit with its selected settings. All three gains disappeared on the independently shuffled data relative to the matched shuffled mean. This is consistent with the models benefiting from within-subject cross-CpG structure on the original data.

## Verification and artifacts

- Completed 532 prediction jobs with zero failed jobs. These included 48 screening folds, 324 tuning folds, 40 confirmation folds, and 120 validation, sensitivity, and control jobs. Four-context screening completed for all methods.
- The 22 automated tests passed. The CPU job checkpoints cover the training folds and independent validation only. The full methylation context completed within the four-thread CPU budget, and process peak RSS was about 4.1 GiB.
- The run is in `../GSE40279-data/model_outputs/cpu/80d4417bbd18d71f/` and occupies about 2.13 GB. Its `comparison_cv.csv`, `comparison_validation.csv`, and `paired_validation_comparisons.csv` provide pooled metrics and uncertainty.
- Each method directory contains the requested CSV tables, selected configuration JSON, compressed validation predictions, selected pooled OOF predictions in Parquet, an index for all candidate OOF archives, and a Markdown report. The `figures/` directory contains PNG and PDF files with matching CSV data. The mean baseline has no tuning plot because it has no hyperparameters. The output check verified all prediction checkpoints, 7,177,500 validation prediction rows and 3,672,000 selected out-of-fold rows per method, and 35 figure triplets. A second complete invocation reused the verified predictions and exports.

The bounded grid cannot establish a global optimum. Five-fold confirmation reuses the cohort used for selection. Paired intervals reflect sampling of the evaluated subjects conditional on the fitted models and do not incorporate selection or retraining uncertainty. The comparison used the common 10k target panel. The separately defined 75k target panel remains available for a distinct prediction task. See the [protocol and metric definitions](CPU_METHODS.md).
