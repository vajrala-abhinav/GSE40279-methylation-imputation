# PCA and latent structure in GSE40279

**Presentation takeaway.** Methylation profiles have strong leading linear structure that largely disappears when individual CpGs are shuffled. Much of the variance is still distributed across a long tail. In the full eligible context, the first 10 PCs explain **29.86%** of the original variance versus **2.61%** after shuffling, and the original data take **354 PCs** to reach 90%.


**Slide 1** shows how shuffling changes the spectrum and how much variance remains in the tail.

![Original versus shuffled cumulative explained variance](figures/05_original_vs_shuffled.png)

**Slide 2** uses age as an exploratory overlay on the fitted score space.

![PC1 and PC2 scores colored by age](figures/03_scores_by_age.png)

[Methods](METHODS.md) · [Results](RESULTS.md) · [Three-minute speaking notes](SPEAKING_NOTES.md) · [Presentation hub](../README.md)

## Research question and method

How much of the variation across subjects can a small number of linear directions represent? How does that change when we disrupt the alignment between CpGs within each subject?

- Used the **459 frozen GSE40279 training subjects** and four prefixes of the same training-derived variance ranking. The contexts contain 10,000, 75,000, 235,021, and 470,043 CpGs. Validation and final-test records were outside the analysis. [GEO study](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279)
- Centered each CpG using its training mean. Covariance PCA retained the original beta scale, so higher-variance CpGs could contribute more. The script accumulated the float64 subject Gram matrix in feature blocks and eigendecomposed the resulting 459 × 459 matrix. Centering allows at most 458 PCs. The selected training values were complete.
- Refit PCA after independently permuting each CpG across the same training subjects with the project's frozen training seed, `94279`. The analysis verified that shuffling preserved each CpG's empirical distribution and the total variance in every context. The same CpG uses the same permutation across nested contexts.
- Joined chronological age and recorded sex **after** fitting PCA. All 459 subjects contribute to each plot and correlation. The largest-magnitude score on each PC is oriented positive for reproducibility. PC signs are arbitrary, and independently fitted contexts can have different directions.

## Key numerical results

Percentages below are cumulative explained variance on **original** profiles. The last four columns are the minimum number of PCs required for each threshold. [Original and shuffled numerical summary](tables/variance_summary.csv)

| Context (CpGs) | First 10 | First 20 | First 50 | First 100 | PCs for 50% | PCs for 75% | PCs for 90% | PCs for 95% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10k (10,000) | 14.22% | 18.53% | 28.82% | 42.93% | 129 | 257 | 362 | 405 |
| 75k (75,000) | 25.39% | 29.83% | 39.43% | 51.29% | 94 | 238 | 357 | 404 |
| Half (235,021) | 29.47% | 34.18% | 43.37% | 54.35% | 79 | 230 | 354 | 403 |
| Full (470,043) | 29.86% | 34.68% | 43.74% | 54.51% | 78 | 230 | 354 | 403 |

**Shuffling preserves CpG-wise variability and disperses it across more PCs.** The first 10 explain 3.59%, 2.83%, 2.64%, and 2.61% in the four shuffled contexts. In the full context, the number needed for 50% rises from 78 to 212 after shuffling. This supports the presence of shared cross-CpG covariance. The original full context retains only 54.51% by PC100, which leaves substantial variation beyond the leading directions. [Control figure](figures/05_original_vs_shuffled.png)

**Age associations move across PCs.** Among the first 10 PCs, the largest absolute age association at 10k was with PC1 (Pearson (r = -0.406), Spearman (ρ = -0.417)). At 75k it was with PC2 ((r = 0.422), (ρ = 0.433)). The PC1–PC2 views show overlapping recorded-sex groups (236 female, 223 male). The associations and sex overlay are descriptive and unadjusted. [All age correlations](tables/age_pc_correlations.csv) · [Sex score plot](figures/04_scores_by_sex.png)

## Interpretation for the imputation study

| Method | Connection |
| --- | --- |
| KNN / PCA-KNN | Shared directions can organize distances between subjects. Keeping only leading PCs can suppress differences relevant to individual CpGs. |
| Inductive SVD | The leading linear structure motivates low-rank reconstruction. The long tail makes rank a trade-off to evaluate with masked-cell validation. |
| PC ridge | The existing model uses PC coordinates as inputs to a supervised predictor. High explained variance does not imply that a component predicts a particular missing CpG well. |
| Denoising autoencoder | A nonlinear bottleneck can model structure beyond PCA. Its value for reconstruction must be measured using the same held-out masks. |

**Limits.** These are in-sample spectra for one cohort and one deterministic shuffle, so the shuffle gap is descriptive rather than a permutation-test p-value. Age trends can covary with cell composition or technical and demographic factors. The 458-PC ceiling follows from the training sample size. These spectra describe profile variance and do not measure imputation performance or identify an optimal prediction rank.

## Figures and slide plan

Use the PDFs for vector output or the PNGs for slide software.

| Figure | PNG | PDF | Plotted data |
| --- | --- | --- | --- |
| Scree and full spectrum | [PNG](figures/01_scree.png) | [PDF](figures/01_scree.pdf) | [CSV](tables/explained_variance.csv) |
| Cumulative variance by context | [PNG](figures/02_cumulative_by_context.png) | [PDF](figures/02_cumulative_by_context.pdf) | [CSV](tables/explained_variance.csv) |
| Scores colored by age | [PNG](figures/03_scores_by_age.png) | [PDF](figures/03_scores_by_age.pdf) | [CSV](tables/pc_scores.csv) |
| Scores colored by sex | [PNG](figures/04_scores_by_sex.png) | [PDF](figures/04_scores_by_sex.pdf) | [CSV](tables/pc_scores.csv) |
| Original versus shuffled | [PNG](figures/05_original_vs_shuffled.png) | [PDF](figures/05_original_vs_shuffled.pdf) | [CSV](tables/explained_variance.csv) |
| Age–PC correlation heatmap | [PNG](figures/06_age_pc_correlations.png) | [PDF](figures/06_age_pc_correlations.pdf) | [CSV](tables/age_pc_correlations.csv) |

**Use Figures 05 and 03 in a three-minute talk.** Figure 05 answers the structure question directly. Figure 03 illustrates how age relates to the leading directions. If there is room for a third figure, add Figure 02 to show the variance thresholds on a linear axis.

| Time | What to say |
| --- | --- |
| 0:00–0:30 | “We asked how compressible methylation profiles are. We used the 459 training subjects and centered the beta values for four nested sets of CpGs.” |
| 0:30–1:30 | “Figure 05 compares the originals with CpGs shuffled independently across subjects. The full context goes from almost 30% to under 3% at 10 PCs. The same original data still need 354 PCs for 90%.” |
| 1:30–2:15 | “Figure 03 shows an exploratory age gradient. Age is most associated with PC1 at 10k and PC2 at 75k among the first 10 PCs. Neither age nor sex was used to construct the axes.” |
| 2:15–3:00 | “Shared variation motivates PCA-KNN, SVD, and PC ridge. A denoising autoencoder can also use nonlinear structure. Choosing a method still depends on how accurately it predicts the masked values.” |

## Reproduce

The figures and tables above are ready to use. To regenerate them from a checkout with the prepared external dataset and installed repository dependencies, run the following from the repository root. Use `.\.venv\Scripts\python.exe` on Windows.

```bash
.venv/bin/python reports/presentation/01_PCA/run_analysis.py
```

The script honors `METHYLATION_DATA_ROOT` or `--data-root`. It accepts `--output` to write regenerated artifacts elsewhere. The 10k original spectrum matches the existing dataset QC spectrum within numerical tolerance. The block-Gram implementation was also checked against direct SVD on a small matrix. [Analysis provenance and checksums](analysis_manifest.json)
