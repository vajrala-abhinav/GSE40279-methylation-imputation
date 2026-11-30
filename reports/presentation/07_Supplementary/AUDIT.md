# Source and compatibility audit

The source CPU run is `reports/cpu/80d4417bbd18d71f/`. The 45 supplied DAE files were verified and imported byte for byte under `reports/dae/dae-853afd4f663aa82d/`. The independent PCA source is the existing `01_PCA/` report. The presentation uses archived outputs and does not refit or retune models. [Machine-readable audit](audit.json)

| Item | Verified |
| --- | --- |
| Dataset | CPU and DAE manifests match the official GEO sources and the frozen prepared dataset. The DAE manifest hash matches the supplied run record. |
| Partitions | CPU and DAE use the same ordered 459 training and 99 validation IDs. The DAE export excludes the reserved 98. |
| Targets and contexts | The DAE 75k list matches the frozen list, and its exact 10k prefix is the shared evaluation panel. CV fold-specific ranks match the archived CPU ranks. The primary and controlled comparisons use 10k and 75k contexts respectively and predict the same 10k targets. |
| Masks | All 20 exported validation masks are byte-identical to the frozen masks. Saved subject-by-seed masked counts match those masks at every evaluated rate. Seeds are 40279–40283. DAE and CPU share the three-fold assignments and fold-mask seeds. |
| Metrics and mean | Shared metric, bootstrap, masking, and shuffle code hashes match the DAE run. Normal and shuffled mean RMSEs agree with the CPU source. Pooled RMSEs were independently reconstructed from each subject's saved masked count and RMSE. |
| Uncertainty | Paired bootstrap resamples the 99 validation subjects, retaining all masks and target cells per sampled subject. The audit recomputed 1,000 percentile draws using the frozen seed and matched the existing CPU intervals and the DAE comparisons to the mean. |
| Archive | Included report files match their hashes. The provided handoff excludes per-cell validation predictions, OOF predictions, and the full CpG-wise CSV. Subjectwise sufficient statistics support the paired comparisons. The intervals are descriptive and unadjusted for multiple comparisons. |

**Scope differences.** Five-fold confirmation belongs to the CPU runs. DAE architecture selection used three outer folds and an inner stopping split, followed by independent validation. Only the CPU methods screened the half and full contexts. The common missingness and shuffled plots show the optimized 10k comparisons. The 75k DAE robustness rows remain in the all-conditions CSV for their own context. Coefficients and architectures are selected per context, so the paired context difference describes two frozen configurations.

## Final-test status

The dataset is available, and the CPU completion record and DAE run manifest both show that final-test scoring had not run. The required normal-fit weights are missing from the ZIP and workspace. Retrieve these files from the completed Colab run in Drive, with each sibling `fit.json` for provenance:

- `GSE40279-DAE/results/dae-853afd4f663aa82d/training/normal/top10k/model.pt`
- `GSE40279-DAE/results/dae-853afd4f663aa82d/training/normal/top75k/model.pt`

The complete protocol uses the 98 reserved subjects, five shared 20% masks, the frozen top-10k targets, the same two contexts, and paired bootstrap intervals. This handoff contains independent validation only. Keep the weights and prediction archives outside Git. [Validation comparisons](tables/validation_all_conditions.csv)
