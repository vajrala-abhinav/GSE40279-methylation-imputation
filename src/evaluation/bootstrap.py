"""Paired resampling at the biological subject level."""

import numpy as np


def paired_rmse(first, second, seed=123415, repetitions=1000):
    """Rows are matched subjects; all of a subject's mask/feature observations stay together."""
    if not np.array_equal(first[:, 0], second[:, 0]):
        raise ValueError("Paired uncertainty requires equal per-subject masked counts")
    rng = np.random.default_rng(seed)
    rows = rng.integers(len(first), size=(repetitions, len(first)))
    count = first[rows, 0].sum(axis=1)
    a = np.sqrt(first[rows, 1].sum(axis=1) / count)
    b = np.sqrt(second[rows, 1].sum(axis=1) / count)
    differences = a - b
    lo, hi = np.quantile(differences, [0.025, 0.975])
    return float(lo), float(hi), float(differences.std(ddof=1))
