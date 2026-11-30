# PCA methods

## Research question and method

How much of the variation across subjects can a small number of linear directions represent? How does that change when we disrupt the alignment between CpGs within each subject?

- Used the **459 frozen GSE40279 training subjects** and four prefixes of the same training-derived variance ranking. The contexts contain 10,000, 75,000, 235,021, and 470,043 CpGs. Validation and final-test records were outside the analysis. [GEO study](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279)
- Centered each CpG using its training mean. Covariance PCA retained the original beta scale, so higher-variance CpGs could contribute more. The script accumulated the float64 subject Gram matrix in feature blocks and eigendecomposed the resulting 459 × 459 matrix. Centering allows at most 458 PCs. The selected training values were complete.
- Refit PCA after independently permuting each CpG across the same training subjects with the project's frozen training seed, `94279`. The analysis verified that shuffling preserved each CpG's empirical distribution and the total variance in every context. The same CpG uses the same permutation across nested contexts.
- Joined chronological age and recorded sex **after** fitting PCA. All 459 subjects contribute to each plot and correlation. The largest-magnitude score on each PC is oriented positive for reproducibility. PC signs are arbitrary, and independently fitted contexts can have different directions.
