# Introduction · two minutes

## Slide 1 · What are we predicting?

DNA methylation is a chemical modification measured here at CpG sites across the human genome. Each beta value estimates a methylated fraction from zero to one. Imputation predicts missing beta values from the observed sites in the same profile and patterns learned from other subjects. Accurate imputation helps preserve usable profiles when measurements are missing. We simulate missingness on observed entries so the truth remains available for scoring.

GSE40279 measures whole-blood methylation across ages. The processed matrix has **656 subjects and 473,034 probes**. The frozen split has **459 training, 99 validation, and 98 held-out test subjects**. Training QC retained **470,043 eligible CpGs**. The subject split prevents one individual's profile from appearing in both fitting and evaluation. Age and sex are contextual metadata. Age balances folds and colors PCA scores, while methylation values supply the model inputs. [GEO study](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279)

## Slide 2 · Questions and shared protocol

- **Is there shared low-dimensional structure?** Expect leading directions to capture more variance in original data than after independently shuffling each CpG. The descriptive PCA uses the frozen training ranking and all 459 training subjects. [PCA handoff](../01_PCA/README.md)
- **Does that structure help predict missing sites?** Compare training means with PCA-KNN, inductive SVD, PC ridge, and DAE. Select settings in age-balanced, three-fold training-only CV with fold-specific rankings and models. Only the CPU methods have additional five-fold confirmation on the training cohort.
- **Do larger inputs or stronger models help under the same target task?** For independent validation, refit from the training cohort and use the same 99 subjects, frozen top-10k targets, and five mask seeds. At 20% each seed hides 198,000 observed cells. The final test separately scores the same targets and contexts on 98 subjects with five new 20% masks. Compare the 10k and 75k input contexts separately, and check 10%, 25%, and 50% masking for the optimized setting.
- **Does the gain survive shuffling?** Independently permute observed entries within each CpG, separately within training and validation. Refit with fixed settings and compare to the separately fitted shuffled mean. This keeps the marginal values and disrupts cross-CpG alignment.

**Metrics.** RMSE is the square root of pooled squared prediction error over masked cells. MAE, signed prediction-minus-truth bias, and featurewise R² supplement it. RMSE improvement is the difference between the matched mean and model RMSE, divided by the matched mean RMSE. Paired intervals resample subjects and keep their masks and cells together. [Source and alignment checks](../07_Supplementary/AUDIT.md)

## Speaking cues

- **0:00–0:45.** Define methylation, the beta scale, and why hidden observed values let us evaluate imputation.
- **0:45–1:25.** Give the sample counts and distinguish training CV from independent validation. Explain the fixed targets and the two contexts.
- **1:25–2:00.** Introduce the matched mean, RMSE, and shuffle. Hand off by asking what the PCA spectrum says about the structure that could support imputation.
