"""Reuse train-only bases, query projections, and neighbor distances safely."""

from functools import cached_property

import numpy as np

from src.methods.baseline import center_training, mean_prediction
from src.methods.knn import pca_distances, predict_neighbors, raw_distances
from src.methods.regression import fit_group_ridge, predict_group_ridge, projections
from src.methods.svd import fit_basis, observed_centered, observed_equations, reconstruct


def rank_needed(method, params):
    if method == "svd":
        return params["rank"]
    if method == "regression" or method == "knn" and params["representation"] == "pca":
        return params["dimensions"]
    return 0


class FittedContext:
    def __init__(self, values, targets, candidates):
        self.means, self.centered = center_training(values)
        self.targets = targets
        self.rank = max(rank_needed(method, params) for method, params in candidates)
        self.group_fits = {}

    @cached_property
    def basis(self):
        return fit_basis(self.centered, self.rank)

    @cached_property
    def reference_targets(self):
        return self.centered[:, :self.targets] + self.means[:self.targets]

    @cached_property
    def group_projections(self):
        return projections(self.centered, self.basis.vectors, self.targets, self.basis.training_scores)

    def regression(self, dimensions, alpha):
        key = (dimensions, alpha)
        if key not in self.group_fits:
            self.group_fits[key] = fit_group_ridge(
                self.centered, self.basis, self.targets, dimensions, alpha, self.group_projections)
        return self.group_fits[key]


class Query:
    def __init__(self, fitted, visible):
        self.fitted = fitted
        self.missing = np.isnan(visible)
        self.centered = observed_centered(visible, fitted.means)
        self.distances = {}

    @cached_property
    def projection(self):
        return self.centered @ self.fitted.basis.vectors.T

    @cached_property
    def equations(self):
        return observed_equations(self.fitted.basis, self.centered, self.missing, self.projection)

    @cached_property
    def group_projections(self):
        return projections(self.centered, self.fitted.basis.vectors, self.fitted.targets, self.projection)

    def predict(self, method, params):
        fit = self.fitted
        if method == "mean":
            return mean_prediction(fit.means, len(self.centered), fit.targets)
        if method == "svd":
            return reconstruct(fit.basis, self.equations, fit.means, fit.targets,
                               params["rank"], params["alpha"])
        if method == "regression":
            trained = fit.regression(params["dimensions"], params["alpha"])
            return predict_group_ridge(trained, self.group_projections, fit.means, fit.targets)
        if method != "knn":
            raise ValueError(f"Unknown method {method}")
        key = (params["representation"], params.get("dimensions"), params["metric"])
        if key not in self.distances:
            if params["representation"] == "raw":
                distance = raw_distances(fit.centered, self.centered, ~self.missing)
            else:
                dims = params["dimensions"]
                distance = pca_distances(self.projection[:, :dims],
                                         fit.basis.training_scores[:, :dims], params["metric"])
            self.distances[key] = distance
        predictions, _ = predict_neighbors(self.distances[key], fit.reference_targets,
                                           params["k"], params["weighting"])
        return predictions
