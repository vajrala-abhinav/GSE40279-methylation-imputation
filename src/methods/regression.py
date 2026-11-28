"""Group-excluded principal component ridge regression for p much greater than n."""

import numpy as np
from scipy.linalg import solve

GROUPS = 4


def fit_group_ridge(centered, basis, targets, rank, alpha, group_projections=None):
    """An outcome group never appears in its own training predictor scores."""
    if alpha <= 0 or targets < 2:
        raise ValueError("Positive ridge alpha and two or more targets are required")
    fitted = []
    predictors = basis.vectors[:rank]
    for group in range(min(GROUPS, targets)):
        columns = slice(group, targets, GROUPS)
        if group_projections is None:
            scores = centered @ predictors.T - centered[:, columns] @ predictors[:, columns].T
        else:
            scores = group_projections[group][:, :rank]
        scale = np.maximum(scores.std(axis=0, dtype=np.float64), 1e-8)
        design = scores / scale
        coefficients = solve(design.T @ design + len(design) * alpha * np.eye(rank),
                             design.T @ centered[:, columns], assume_a="pos")
        fitted.append((columns, (coefficients / scale[:, None]).astype(np.float32)))
    return fitted


def projections(centered, vectors, targets, full_scores):
    return [
        full_scores - centered[:, group:targets:GROUPS] @ vectors[:, group:targets:GROUPS].T
        for group in range(min(GROUPS, targets))
    ]


def predict_group_ridge(fitted, group_scores, means, targets):
    result = np.empty((len(group_scores[0]), targets), dtype=np.float32)
    for (columns, coefficients), scores in zip(fitted, group_scores, strict=True):
        result[:, columns] = scores[:, :len(coefficients)] @ coefficients + means[columns]
    return result
