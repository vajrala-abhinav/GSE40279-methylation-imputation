# GSE40279 CPU handoff

The completed run is `80d4417bbd18d71f`. The repository snapshot under [reports/cpu/80d4417bbd18d71f](../reports/cpu/80d4417bbd18d71f) contains summary CSVs, subject-level results, selected configurations, 35 figures with PNG/PDF and CSV data, fold assignments, checksums, dataset and execution manifests, and the original 22-test report. See the [CPU methods](CPU_METHODS.md) and [execution report](CPU_EXECUTION.md) for the experiment specification.

## Optimized 10k context

These rows pool the five shared 20% masks for the 99 independent validation subjects. The target panel is the same 10k CpGs throughout. [Optimized 10k CSV](../reports/cpu/80d4417bbd18d71f/optimized_10k_validation.csv)

| Method | Selected settings | Five-fold OOF RMSE | Validation RMSE | Improvement over matching mean |
| --- | --- | ---: | ---: | ---: |
| Training mean | Per-CpG training mean | 0.155200 | 0.157790 | 0.00% |
| PCA-KNN | 20 PCs, k=40, Euclidean, inverse distance | 0.150146 | 0.151819 | 3.78% |
| Inductive SVD | Rank 50, ridge 0.03 | 0.146877 | 0.148221 | 6.06% |
| Group-excluded PC ridge | 50 PCs, ridge 0.01 | 0.147156 | 0.148569 | 5.84% |

## Controlled 75k context

These rows use the exact same validation subjects, five seeds, and 10k evaluation targets. Here 75k describes the context. The dataset's separate 75k target panel was outside this comparison. [Controlled 75k CSV](../reports/cpu/80d4417bbd18d71f/controlled_75k_validation.csv)

| Method | Selected settings | Five-fold OOF RMSE | Validation RMSE | Improvement over matching mean |
| --- | --- | ---: | ---: | ---: |
| Training mean | Per-CpG training mean | 0.155200 | 0.157790 | 0.00% |
| PCA-KNN | 20 PCs, k=40, Euclidean, inverse distance | 0.150174 | 0.151822 | 3.78% |
| Inductive SVD | Rank 100, ridge 0.03 | 0.146845 | 0.148156 | 6.11% |
| Group-excluded PC ridge | 50 PCs, ridge 0.10 | 0.147359 | 0.148802 | 5.70% |

## Statistical audit

- Replayed three-fold and five-fold subject assignments using training metadata. Each scheme covered all 459 training subjects once as held-out cases, with disjoint fit and held-out parts. Recomputed all eight rankings using the corresponding fit rows and matched the saved identities, variances, means, and missingness. Each fold used one fixed top-10k target panel across methods and contexts. The panel may change between folds.
- Replayed all 33 mask cases, including every CPU validation rate and seed and the five shuffled cases. Verified sample and CpG axes, masked coordinates, observed-only eligibility, ground truth, and case hashes. Independently recalculated RMSE, MAE, and signed bias for all 532 saved prediction jobs. Checked 161 report exports against their recorded hashes.
- Checked the estimator paths. Fold means, PCA, SVD loadings, and fitted coefficients use fold-fit rows. KNN uses fold-fit references. Missing query contributions are excluded from the input to the prediction step. The SVD solve uses observed coordinates, and PC ridge excludes its outcome group. The archived tests include a hidden-value perturbation check.
- Replayed the two split-specific negative-control permutations for the 10k target panel and verified observed marginals and missing positions for all target CpGs. The shuffled jobs match the frozen optimized configurations and shared 20% coordinates. The control comparison uses a separate shuffled training-mean baseline.
- Verified the 75k role used exactly 75,000 context CpGs, with the same 10k validation panel and case files shared by the optimized role. All CV, validation, and shuffled case IDs are disjoint from the locked 98-subject test split. The audit used test IDs from metadata for this check and fitted zero models.

Five-fold confirmation reuses the cohort used for selection. The bounded grid and paired intervals describe the evaluated candidates and subjects. Those intervals do not include retraining or model-selection uncertainty. The source supplied distinct GSM accessions as subject keys, with separate donor deduplication unavailable. [Machine-readable audit](../reports/cpu/80d4417bbd18d71f/cpu_audit.json)

Run the non-training audit from the checkout after restoring the data and the full run directory.

```powershell
.\.venv\Scripts\python.exe scripts/audit_cpu_run.py --run 80d4417bbd18d71f --output cpu_audit.json
```

## Storage and recovery

The prepared dataset and run are present in this cloud instance under `/workspace/GSE40279-data`. Access from a fresh task or a published environment snapshot has not been verified. Use a university-managed OneDrive or SharePoint project folder, for example `Research/GSE40279/GSE40279-data`, as the durable external location. Keep the two GEO originals, the canonical matrix, frozen state, and the full CPU run there as one tree. The original and prepared data plus the CPU run occupy about 5.95 GB before archive overhead. The archive downloads are staged in this workspace. The durable copy requires an authorized destination.

The code, pinned direct dependencies, frozen settings, and source digests support regenerating the data and experiments. Exact archived prediction bytes, folds, ranks, and summaries are preserved in the downloadable archives. Numerical roundoff or graphics may vary with the platform. The completed run retained configurations and predictions. Reusing an estimator for future inference requires fitting it from the frozen settings.

Use the handoff download index and its SHA-256 values to check the transferred archive files. Restore the frozen dataset state into the parent of `GSE40279-data`. Restore the two source files under `raw/` and the matrix under `processed/`, or recreate them using the [dataset setup instructions](../README.md) and the recorded source hashes. Extract the report, prediction, and replay archives together under `GSE40279-data/model_outputs/cpu/`. Each archive preserves its own paths inside `80d4417bbd18d71f/`. Pass `--run 80d4417bbd18d71f` to the audit directly. Set `METHYLATION_DATA_ROOT` in a future task to the location of the restored data tree.
