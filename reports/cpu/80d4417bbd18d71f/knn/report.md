# KNN / PCA-KNN

Neighbors are exclusively fitted training subjects. Raw distances are normalized Euclidean distances on observed query CpGs. PCA distances use training-mean-centered projections with missing query contributions set to zero. The grid varies k, PCA dimension, Euclidean/cosine distance where applicable, and uniform/inverse-distance weights.

The shared three-fold training-only design uses fold-specific rankings and a paired top-10k target panel. Age balances folds. Five-fold confirmation evaluates frozen settings with independently constructed folds. The test partition remains locked.

## Four-context screening

| Context | Pooled OOF RMSE | Fold RMSE SD |
| --- | ---: | ---: |
| top10k | 0.154299 | 0.000673 |
| top75k | 0.154640 | 0.000595 |
| top50pct | 0.154962 | 0.000535 |
| full | 0.155009 | 0.000534 |

## Selected configurations

- **controlled75k** uses `top75k` with `{"dimensions": 20, "k": 40, "metric": "euclidean", "representation": "pca", "weighting": "distance"}`. Selection RMSE was 0.150269 and five-fold confirmation RMSE was 0.150174.
- **optimized** uses `top10k` with `{"dimensions": 20, "k": 40, "metric": "euclidean", "representation": "pca", "weighting": "distance"}`. Selection RMSE was 0.150287 and five-fold confirmation RMSE was 0.150146.

## Independent validation and negative controls

| Role | Data | Masked | RMSE | Matched mean RMSE | Improvement |
| --- | --- | ---: | ---: | ---: | ---: |
| controlled75k | normal | 20% | 0.151822 | 0.157790 | 3.78% |
| optimized | normal | 10% | 0.151617 | 0.157935 | 4.00% |
| optimized | normal | 20% | 0.151819 | 0.157790 | 3.78% |
| optimized | normal | 25% | 0.151825 | 0.157641 | 3.69% |
| optimized | normal | 50% | 0.152837 | 0.157512 | 2.97% |
| optimized | shuffled | 20% | 0.159109 | 0.157364 | -1.11% |

## Runtime and limitations

Process high-water RSS during validation was 4180 MiB. The result tables contain shared fitting, method-specific fitting, and query times. Shared timings apply to multiple candidates in a context. Timings reflect cache reuse and execution order.

The bounded screening and tuning grid does not establish a global optimum. Five-fold confirmation reuses the training cohort and is descriptive after selection. Individual subjects are the resampling units. The paired intervals are conditional on the fitted models and exclude between-cohort and model-selection uncertainty.
