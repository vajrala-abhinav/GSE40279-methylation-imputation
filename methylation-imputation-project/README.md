# DNA Methylation Imputation Project

Statistical Machine Learning group project using GSE40279 DNA methylation data.

## Project goals

1. Establish whether DNA methylation profiles contain predictive multivariate structure.
2. Evaluate how predictive performance changes with available CpG context.
3. Compare model families that make different structural assumptions.
4. Evaluate whether imputed profiles preserve downstream age-prediction signal.

## Current model families

- CpG mean baseline
- KNN / PCA-KNN
- Low-rank SVD / matrix-completion methods
- Regularized regression
- Denoising autoencoder

## Repository rules

- Do not commit the full methylation matrix or large generated artifacts.
- Subject splits, feature lists, and masks must be frozen and shared across methods.
- Feature ranking and preprocessing decisions must use training data only.
- Age is metadata and must not be included as a predictor for methylation imputation.
- The final test set must not be used for model selection or tuning.
