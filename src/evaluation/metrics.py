"""Shared masked-cell metrics and sufficient statistics for subject and CpG pooling."""

import numpy as np


def masked_metrics(truth, prediction, row, col, subjects, features):
    truth = np.asarray(truth, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if not len(truth) or prediction.shape != truth.shape or not (
        np.isfinite(truth).all() and np.isfinite(prediction).all()
    ):
        raise ValueError("Masked scoring requires matched finite predictions and truth")
    residual = prediction - truth
    loss = residual ** 2
    absolute = np.abs(residual)

    def stats(indices, n, featurewise=False):
        vectors = [np.bincount(indices, weights=x, minlength=n)
                   for x in (np.ones(len(loss)), loss, absolute, residual)]
        if featurewise:
            vectors.extend(np.bincount(indices, weights=x, minlength=n) for x in (truth, truth ** 2))
        return np.stack(vectors, axis=1)

    return stats(row, subjects), stats(col, features, featurewise=True)


def r2_scores(feature_stats):
    count, squared, _, _, total, total_sq = feature_stats.T
    ss = total_sq - np.divide(total ** 2, count, out=np.zeros_like(total), where=count > 0)
    valid = (count >= 2) & (ss > 1e-12)
    normalized = np.divide(squared, ss, out=np.full_like(ss, np.nan), where=valid)
    return 1 - normalized


def summary(subject_stats, feature_stats):
    count, squared, absolute, bias = subject_stats.sum(axis=0)
    values = r2_scores(feature_stats)
    finite = values[np.isfinite(values)]
    return {
        "masked_cells": int(count), "rmse": float(np.sqrt(squared / count)),
        "mae": float(absolute / count), "bias": float(bias / count),
        "median_cpg_r2": float(np.median(finite)) if len(finite) else None,
        "positive_cpg_r2_pct": float(100 * (finite > 0).mean()) if len(finite) else None,
        "cpg_r2_defined": len(finite),
    }


def relative_rmse(rmse, baseline):
    return 100 * (baseline - rmse) / baseline if baseline > 0 else 0.0
