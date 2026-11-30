# Denoising autoencoder methods and results

Dataset: Official GSE40279.

The tied-weight network reconstructs beta profiles from centered observed inputs and separate natural and artificial missingness indicators. Loss is computed on artificial omissions only. The common experiment masks the top-10k targets and preserves observed context at 75k.

Architecture selection used training-only subject-level CV and pooled masked reconstruction RMSE. Inner training splits determined stopping epochs, then fresh outer fits scored their held-out folds. Final fits used the median selected epoch and independent validation masks. The shuffled control refit the frozen settings with independent within-CpG permutations.

## Selected configurations

| Context | Architecture | Bottleneck | Refit epochs | CV RMSE |
| --- | --- | ---: | ---: | ---: |
| top10k | alternative | 20 | 20 | 0.149941 |
| top75k | alternative | 20 | 20 | 0.150022 |

## Independent validation and shuffled controls

| Context | Condition | Masked | RMSE | Matched mean RMSE | Improvement |
| --- | --- | ---: | ---: | ---: | ---: |
| top10k | normal | 10% | 0.151594 | 0.157935 | 4.01% |
| top10k | normal | 20% | 0.151454 | 0.157790 | 4.02% |
| top10k | normal | 25% | 0.151309 | 0.157641 | 4.02% |
| top10k | normal | 50% | 0.151109 | 0.157512 | 4.07% |
| top10k | shuffled | 20% | 0.157834 | 0.157364 | -0.30% |
| top75k | normal | 10% | 0.151383 | 0.157935 | 4.15% |
| top75k | normal | 20% | 0.151299 | 0.157790 | 4.11% |
| top75k | normal | 25% | 0.151176 | 0.157641 | 4.10% |
| top75k | normal | 50% | 0.151084 | 0.157512 | 4.08% |
| top75k | shuffled | 20% | 0.157785 | 0.157364 | -0.27% |

CV target identities may vary by fold. The architecture search was bounded. Paired subject-level intervals capture observed validation-cohort variability conditional on the fitted models. The final held-out partition stayed locked.
