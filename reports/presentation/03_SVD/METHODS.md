# Inductive SVD methods

Inductive SVD asks whether shared linear directions can reconstruct unobserved CpGs from a partial profile. The training matrix is centered by its CpG means. A subject-space eigendecomposition yields the leading feature loadings, which are frozen before scoring held-out subjects.

For an incomplete query, let Vₒ be the rows of the fitted loading matrix for observed CpGs and xₒ the corresponding centered beta values. Solve the ridge-regularized least-squares problem that minimizes the squared residual between xₒ and Vₒz plus α times the squared norm of z. Use the fitted latent scores z to reconstruct the target coordinates, add the training means, and clip to the beta range. The model estimates query scores from observed values alone.

A linear basis captures shared directions efficiently. The PCA analysis shows a long variance tail, so the rank that predicts missing targets well must be selected through masked reconstruction.

Validation used the frozen 99-subject split, the top-10k targets, and identical masks across methods. Results are pooled over masked observed beta values. [Shared protocol](../00_Introduction/README.md)
