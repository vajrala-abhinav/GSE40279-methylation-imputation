"""Training-only centering and the mean imputation baseline."""

import numpy as np


def center_training(values):
    means = np.nanmean(values, axis=0, dtype=np.float64).astype(np.float32)
    if not np.isfinite(means).all():
        raise ValueError("At least one training feature has no observations")
    centered = values - means
    np.nan_to_num(centered, copy=False, nan=0)
    return means, centered


def mean_prediction(means, subjects, targets):
    return np.broadcast_to(means[:targets], (subjects, targets))
