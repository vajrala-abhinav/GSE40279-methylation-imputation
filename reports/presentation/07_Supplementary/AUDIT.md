# Source and compatibility audit

The source CPU run is `reports/cpu/80d4417bbd18d71f/`. The 45 supplied DAE files were verified and imported byte for byte under `reports/dae/dae-853afd4f663aa82d/`. The independent PCA source is the existing `01_PCA/` report. The validation presentation uses archived outputs. The final test uses CPU refits on training data with the same frozen settings and the supplied fitted DAE weights. [Machine-readable audit](audit.json)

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


## Final-test completion

The final protocol was committed at `bddd08f` before opening test profiles. It fixed the 98-subject IDs and top-10k target list, the five seeds 50279–50283, 20% artificial missingness, both feature contexts, the archived model settings and checkpoint hashes, and a paired 1,000-draw subject bootstrap. The same observed target coordinates were hidden for every method in both contexts.

The normal-data DAE checkpoints were supplied with their fit records. Both passed byte count and SHA-256 verification, ordered CpG and architecture checks, and strict state dictionary loading. The checkpoint seed, 20-epoch loss histories, and stored means matched the archived refits and the original training cohort. DAE predictions used fixed weights on CPU. The CPU methods were refitted on the original 459 training records. All model fitting and settings were fixed before test values were accessed.

An independent check verified the original matrix checksum, recreated the exact five mask coordinates without refitting, recovered all 50 per-seed score rows from the saved predictions and verified all 20 model-pair intervals. Raw predictions, score sufficient statistics, mask truth and weights are in the external data root.

The subject-bootstrap intervals condition on the fitted models and evaluated cohort. They do not quantify training or between-cohort uncertainty. The DAE used CPU inference for test and GPU inference in the prior run. [Frozen protocol](tables/final_test_protocol.json) · [Final-test metrics](tables/final_test_comparison.csv) · [Completion record](tables/final_test_completion.json)
