"""Inductive low-rank reconstruction on a training subject Gram matrix."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh, solve


@dataclass(frozen=True)
class Basis:
    vectors: np.ndarray
    training_scores: np.ndarray


def fit_basis(centered, rank):
    n, p = centered.shape
    if not 1 <= rank <= min(n - 1, p):
        raise ValueError(f"Invalid rank {rank} for {n} training subjects and {p} features")
    gram = (centered @ centered.T).astype(np.float64)
    spectrum, left = eigh(gram, subset_by_index=(n - rank, n - 1))
    if spectrum[0] <= max(spectrum[-1], 1.0) * 1e-9:
        raise ValueError("Requested rank exceeds the numerical training rank")
    order = slice(None, None, -1)
    scores = left[:, order] * np.sqrt(spectrum[order])
    transform = (left[:, order] / np.sqrt(spectrum[order])).T.astype(np.float32)
    vectors = transform @ centered
    return Basis(vectors, scores.astype(np.float32))


def observed_centered(values, means):
    centered = values - means
    np.nan_to_num(centered, copy=False, nan=0)
    return centered


def observed_equations(basis, centered, missing, projection=None):
    """Compute the right-hand sides and observed-only Grams once at maximum rank."""
    vectors = basis.vectors
    rhs = centered @ vectors.T if projection is None else projection
    total = (vectors @ vectors.T).astype(np.float64)
    grams = np.repeat(total[None, :, :], len(centered), axis=0)
    for row, unknown in enumerate(missing):
        if unknown.any():
            excluded = vectors[:, unknown]
            grams[row] -= excluded @ excluded.T
    return rhs, grams


def reconstruct(basis, equations, means, targets, rank, alpha):
    rhs, grams = equations
    diagonal = alpha * np.eye(rank)
    if alpha <= 0:
        raise ValueError("SVD projection requires positive ridge regularization")
    scores = np.stack([
        solve(gram[:rank, :rank] + diagonal, right[:rank], assume_a="pos")
        for gram, right in zip(grams, rhs, strict=True)
    ]).astype(np.float32)
    return scores @ basis.vectors[:rank, :targets] + means[:targets]
