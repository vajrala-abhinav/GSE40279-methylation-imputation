# Group-excluded PC ridge

Targets are partitioned into four interleaved groups by training rank. A training PCA basis compresses the predictor space. The entire outcome group is removed from that group's predictor scores in training and inference. Training score scales normalize the per-subject ridge penalty.

The shared three-fold training-only design uses fold-specific rankings and a paired top-10k target panel. Age balances folds. Five-fold confirmation evaluates frozen settings with independently constructed folds. The test partition remains locked.

## Four-context screening

| Context | Pooled OOF RMSE | Fold RMSE SD |
| --- | ---: | ---: |
| top10k | 0.147874 | 0.000527 |
| top75k | 0.148140 | 0.000520 |
| top50pct | 0.148551 | 0.000563 |
| full | 0.148639 | 0.000575 |

## Selected configurations

- **controlled75k** uses `top75k` with `{"alpha": 0.1, "dimensions": 50}`. Selection RMSE was 0.147629 and five-fold confirmation RMSE was 0.147359.
- **optimized** uses `top10k` with `{"alpha": 0.01, "dimensions": 50}`. Selection RMSE was 0.147481 and five-fold confirmation RMSE was 0.147156.

## Independent validation and negative controls

| Role | Data | Masked | RMSE | Matched mean RMSE | Improvement |
| --- | --- | ---: | ---: | ---: | ---: |
| controlled75k | normal | 20% | 0.148802 | 0.157790 | 5.70% |
| optimized | normal | 10% | 0.148409 | 0.157935 | 6.03% |
| optimized | normal | 20% | 0.148569 | 0.157790 | 5.84% |
| optimized | normal | 25% | 0.148628 | 0.157641 | 5.72% |
| optimized | normal | 50% | 0.150337 | 0.157512 | 4.56% |
| optimized | shuffled | 20% | 0.158137 | 0.157364 | -0.49% |

## Runtime and limitations

Process high-water RSS during validation was 4180 MiB. The result tables contain shared fitting, method-specific fitting, and query times. Shared timings apply to multiple candidates in a context. Timings reflect cache reuse and execution order.

The bounded screening and tuning grid does not establish a global optimum. Five-fold confirmation reuses the training cohort and is descriptive after selection. Individual subjects are the resampling units. The paired intervals are conditional on the fitted models and exclude between-cohort and model-selection uncertainty.
