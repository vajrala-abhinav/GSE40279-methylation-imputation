# PC ridge methods

PC ridge is the existing grouped, supervised regression method. It uses low-dimensional scores to predict target CpGs directly and adds an L2 coefficient penalty for stability with many CpGs and relatively few subjects.

The targets are partitioned into four fixed interleaved groups according to the training ranking. For each output group, the fitted PCA loadings compress the available predictors, and every CpG in that outcome group is removed from its predictor scores. This keeps the outcome group's observed values from entering its own predictors. Fold-training score scales define the penalty. Missing query inputs contribute zero after training centering, and fitted coefficients predict the outcome group.

The supervised objective differs from maximizing explained covariance. Group exclusion prevents copying and gives up some potentially useful observed CpGs. The linear prediction rule may also miss nonlinear relationships.

Validation used the frozen 99-subject split, the top-10k targets, and identical masks across methods. Results are pooled over masked observed beta values. [Shared protocol](../00_Introduction/README.md)
