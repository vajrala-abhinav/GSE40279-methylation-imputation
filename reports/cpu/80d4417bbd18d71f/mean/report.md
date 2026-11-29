# Training mean

Each prediction is the corresponding training CpG mean.

The shared three-fold training-only design uses fold-specific rankings and a paired top-10k target panel. Age balances folds. Five-fold confirmation evaluates frozen settings with independently constructed folds. The test partition remains locked.

## Four-context screening

| Context | Pooled OOF RMSE | Fold RMSE SD |
| --- | ---: | ---: |
| top10k | 0.155256 | 0.000440 |
| top75k | 0.155256 | 0.000440 |
| top50pct | 0.155256 | 0.000440 |
| full | 0.155256 | 0.000440 |

## Selected configurations

- **controlled75k** uses `top75k` with `{}`. Selection RMSE was 0.155256 and five-fold confirmation RMSE was 0.155200.
- **optimized** uses `top10k` with `{}`. Selection RMSE was 0.155256 and five-fold confirmation RMSE was 0.155200.

## Independent validation and negative controls

| Role | Data | Masked | RMSE | Matched mean RMSE | Improvement |
| --- | --- | ---: | ---: | ---: | ---: |
| controlled75k | normal | 20% | 0.157790 | 0.157790 | 0.00% |
| optimized | normal | 10% | 0.157935 | 0.157935 | 0.00% |
| optimized | normal | 20% | 0.157790 | 0.157790 | 0.00% |
| optimized | normal | 25% | 0.157641 | 0.157641 | 0.00% |
| optimized | normal | 50% | 0.157512 | 0.157512 | 0.00% |
| optimized | shuffled | 20% | 0.157364 | 0.157364 | 0.00% |

## Runtime and limitations

Process high-water RSS during validation was 4180 MiB. The result tables contain shared fitting, method-specific fitting, and query times. Shared timings apply to multiple candidates in a context. Timings reflect cache reuse and execution order.

The bounded screening and tuning grid does not establish a global optimum. Five-fold confirmation reuses the training cohort and is descriptive after selection. Individual subjects are the resampling units. The paired intervals are conditional on the fitted models and exclude between-cohort and model-selection uncertainty.
