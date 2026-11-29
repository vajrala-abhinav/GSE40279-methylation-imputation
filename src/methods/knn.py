"""Inductive KNN using observed-query distances or training PCA scores."""

import numpy as np
from scipy.spatial.distance import cdist


def raw_distances(centered_train, centered_query, observed):
    """Observed-query RMS distance; natural reference NA uses training means."""
    if not observed.any(axis=1).all():
        raise ValueError("Raw KNN requires at least one observed feature per query")
    reference_ss = np.square(centered_train)
    sq = observed.astype(np.float32) @ reference_ss.T
    sq += np.einsum("ij,ij->i", centered_query, centered_query)[:, None]
    sq -= 2 * (centered_query @ centered_train.T)
    return np.sqrt(np.maximum(sq, 0) / observed.sum(axis=1)[:, None])


def pca_distances(query, reference, metric):
    distances = cdist(query, reference, metric=metric)
    return np.nan_to_num(distances, nan=1.0)


def predict_neighbors(distances, reference_targets, k, weighting):
    if not 1 <= k <= reference_targets.shape[0]:
        raise ValueError("k exceeds the number of training references")
    indices = np.argsort(distances, axis=1, kind="stable")[:, :k]
    selected = np.take_along_axis(distances, indices, axis=1)
    if weighting == "uniform":
        weights = np.full_like(selected, 1 / k, dtype=np.float32)
    elif weighting == "distance":
        exact = selected <= 1e-10
        weights = np.where(exact.any(axis=1, keepdims=True), exact,
                           1 / np.maximum(selected, 1e-10))
        weights = (weights / weights.sum(axis=1, keepdims=True)).astype(np.float32)
    else:
        raise ValueError(f"Unknown neighbor weighting {weighting}")
    prediction = np.stack([weight @ reference_targets[index]
                           for index, weight in zip(indices, weights, strict=True)])
    return prediction, indices
