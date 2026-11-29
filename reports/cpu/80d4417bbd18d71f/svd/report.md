# Inductive SVD

An eigendecomposition of the centered training subject Gram matrix produces the feature loadings. Each query estimates latent scores by ridge least squares restricted to observed CpGs, and then reconstructs the target CpGs.

The shared three-fold training-only design uses fold-specific rankings and a paired top-10k target panel. Age balances folds. Five-fold confirmation evaluates frozen settings with independently constructed folds. The test partition remains locked.

## Four-context screening

| Context | Pooled OOF RMSE | Fold RMSE SD |
| --- | ---: | ---: |
| top10k | 0.147329 | 0.000536 |
| top75k | 0.148015 | 0.000528 |
| top50pct | 0.148510 | 0.000573 |
| full | 0.148617 | 0.000587 |

## Selected configurations

- **controlled75k** uses `top75k` with `{"alpha": 0.03, "rank": 100}`. Selection RMSE was 0.147215 and five-fold confirmation RMSE was 0.146845.
- **optimized** uses `top10k` with `{"alpha": 0.03, "rank": 50}`. Selection RMSE was 0.147235 and five-fold confirmation RMSE was 0.146877.

## Independent validation and negative controls

| Role | Data | Masked | RMSE | Matched mean RMSE | Improvement |
| --- | --- | ---: | ---: | ---: | ---: |
| controlled75k | normal | 20% | 0.148156 | 0.157790 | 6.11% |
| optimized | normal | 10% | 0.148270 | 0.157935 | 6.12% |
| optimized | normal | 20% | 0.148221 | 0.157790 | 6.06% |
| optimized | normal | 25% | 0.148116 | 0.157641 | 6.04% |
| optimized | normal | 50% | 0.148386 | 0.157512 | 5.79% |
| optimized | shuffled | 20% | 0.158296 | 0.157364 | -0.59% |

## Runtime and limitations

Process high-water RSS during validation was 4180 MiB. The result tables contain shared fitting, method-specific fitting, and query times. Shared timings apply to multiple candidates in a context. Timings reflect cache reuse and execution order.

The bounded screening and tuning grid does not establish a global optimum. Five-fold confirmation reuses the training cohort and is descriptive after selection. Individual subjects are the resampling units. The paired intervals are conditional on the fitted models and exclude between-cohort and model-selection uncertainty.
