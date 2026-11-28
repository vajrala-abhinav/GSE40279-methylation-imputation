"""Statistical boundaries and numerical correctness for the CPU methods."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.data.controls import permute_columns, verify_marginals
from src.data.loaders import Dataset, Methylation
from src.evaluation.bootstrap import paired_rmse
from src.evaluation.metrics import masked_metrics, r2_scores, relative_rmse, summary
from src.experiments.design import Design, MaskCase, split_folds
from src.experiments.fit import FittedContext, Query
from src.methods.knn import predict_neighbors, raw_distances
from src.methods.regression import GROUPS

CONFIGS = {
    "mean": {},
    "knn": {"representation": "pca", "k": 3, "dimensions": 3,
            "metric": "euclidean", "weighting": "uniform"},
    "svd": {"rank": 5, "alpha": 0.03},
    "regression": {"dimensions": 4, "alpha": 0.1},
}


class CPUIntegrity(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(21)
        self.training = rng.uniform(0.05, 0.95, (30, 22)).astype(np.float32)
        self.query = rng.uniform(0.05, 0.95, (11, 22)).astype(np.float32)
        self.subjects = tuple(f"GSM{100 + i}" for i in range(len(self.query)))
        self.features = tuple(f"cg{i:08d}" for i in range(22))
        self.targets = self.features[:8]

    def test_age_balanced_folds_partition_only_training_subjects(self):
        n = len(self.training)
        metadata = pd.DataFrame({
            "sample_id": [f"GSM{i + 1:03d}" for i in range(n)],
            "subject_id": [f"p{i}" for i in range(n)],
            "split": "train", "age": 10 + np.arange(n, dtype=float),
        })
        for k in (3, 5):
            folds, bins = split_folds(metadata, k, 11, 5)
            self.assertEqual(bins, 5)
            np.testing.assert_array_equal(np.sort(np.concatenate([held for _, held in folds])),
                                          np.arange(n))
            for fit, held in folds:
                self.assertFalse(np.intersect1d(fit, held).size)
                counts = np.bincount((metadata.iloc[held]["age"].to_numpy().astype(int) - 10) // 6)
                self.assertTrue((counts > 0).all())
            reordered = metadata.sample(frac=1, random_state=14)
            next_folds, _ = split_folds(reordered, k, 11, 5)
            for (_, left), (_, right) in zip(folds, next_folds, strict=True):
                self.assertEqual(set(metadata.iloc[left]["sample_id"]), set(reordered.iloc[right]["sample_id"]))
        metadata.loc[0, "split"] = "test"
        with self.assertRaisesRegex(ValueError, "training partition only"):
            split_folds(metadata, 3, 11, 5)
        with self.assertRaises(PermissionError):
            Dataset.load_columns(object(), "test", self.features)

    def test_fold_specific_ranking_uses_only_fold_fit_observations(self):
        qc = {"minimum_observed": 2, "minimum_sample_variance": 1e-8,
              "maximum_missing_fraction": 0.05}
        fit, held = np.arange(20), np.arange(20, 30)
        modified = self.training.copy()
        modified[held, 0] = 0.5
        modified[held, 1] = np.resize([0, 1], len(held))
        ranked = []
        for values in (self.training, modified):
            design = SimpleNamespace(
                master=SimpleNamespace(values=values, cpg_ids=self.features),
                manifest={"config": {"qc": qc}},
            )
            ranked.append(Design.rank(design, fit))
        pd.testing.assert_frame_equal(*ranked)
        next_fold = SimpleNamespace(master=SimpleNamespace(values=modified, cpg_ids=self.features),
                                    manifest={"config": {"qc": qc}})
        self.assertNotEqual(ranked[0]["cpg_id"].tolist(),
                            Design.rank(next_fold, held)["cpg_id"].tolist())
        self.assertAlmostEqual(ranked[0].set_index("cpg_id").loc[self.features[1], "train_variance"],
                               np.var(self.training[fit, 1], ddof=1), places=7)

    def test_masks_are_reproducible_and_exclude_natural_missingness(self):
        observed = self.query.copy()
        observed[0, 0] = np.nan
        make = lambda seed: MaskCase.create(self.subjects, self.targets, observed[:, :8], seed, 0.2)
        case = make(99)
        np.testing.assert_array_equal(case.row, make(99).row)
        np.testing.assert_array_equal(case.col, make(99).col)
        self.assertFalse(np.array_equal(case.col, make(100).col))
        self.assertEqual(len(case.truth), 17)
        self.assertTrue(np.isfinite(case.truth).all())
        visible = case.mask(observed, self.subjects, self.targets)
        self.assertTrue(np.isnan(visible[case.row, case.col]).all())
        self.assertTrue(np.isnan(visible[0, 0]))
        with self.assertRaisesRegex(ValueError, "axes"):
            case.mask(observed, self.subjects[::-1], self.targets)

    def test_changing_masked_truth_cannot_change_any_method_prediction(self):
        rng = np.random.default_rng(2)
        hidden = rng.random((len(self.query), len(self.targets))) < 0.2
        changed = self.query.copy()
        changed[:, :8][hidden] = 1 - self.query[:, :8][hidden]
        fit = FittedContext(self.training, len(self.targets), CONFIGS.items())
        inputs = []
        for query in (self.query, changed):
            case = MaskCase.create(self.subjects, self.targets, query[:, :8], 0, 0.2, hidden)
            inputs.append(Query(fit, case.mask(query, self.subjects, self.targets)))
        for method, params in CONFIGS.items():
            with self.subTest(method=method):
                np.testing.assert_array_equal(inputs[0].predict(method, params), inputs[1].predict(method, params))

    def test_knn_uses_only_training_references_and_observed_query_features(self):
        reference = np.array([[0.0, 0.4], [0.9, 0.2], [0.2, 0.9]])
        query, observed = np.array([[0.1, 0.0]]), np.array([[True, False]])
        distances = raw_distances(reference, query, observed)
        np.testing.assert_allclose(distances[0], [0.1, 0.8, 0.1])
        predictions, indices = predict_neighbors(distances, reference, 2, "uniform")
        self.assertEqual(set(indices[0]), {0, 2})
        np.testing.assert_allclose(predictions, [[0.1, 0.65]])

    def test_svd_matches_observed_only_ridge_equations_and_training_basis(self):
        fit = FittedContext(self.training, 8, CONFIGS.items())
        changed_training = self.training.copy()
        changed_training[:15, 10:] = 0.5
        other = FittedContext(changed_training, 8, CONFIGS.items())
        first = fit.basis.vectors
        self.assertFalse(np.allclose(first.T @ first, other.basis.vectors.T @ other.basis.vectors))
        held = self.query.copy()
        held[:, [0, 4, 7]] = np.nan
        result = Query(fit, held).predict("svd", CONFIGS["svd"])
        params = CONFIGS["svd"]
        row = held[0]
        visible = np.isfinite(row)
        basis = first[:params["rank"], visible]
        score = np.linalg.solve(basis @ basis.T + params["alpha"] * np.eye(params["rank"]),
                                basis @ (row[visible] - fit.means[visible]))
        np.testing.assert_allclose(result[0], fit.means[:8] + score @ first[:params["rank"], :8],
                                   atol=2e-6)

    def test_regularized_regression_removes_its_entire_outcome_group(self):
        fit = FittedContext(self.training, 8, CONFIGS.items())
        adjusted = self.query.copy()
        adjusted[:, :8:GROUPS] = 1 - self.query[:, :8:GROUPS]
        first = Query(fit, self.query).predict("regression", CONFIGS["regression"])
        second = Query(fit, adjusted).predict("regression", CONFIGS["regression"])
        np.testing.assert_allclose(first[:, :8:GROUPS], second[:, :8:GROUPS], atol=1e-6)
        self.assertGreater(np.max(np.abs(first - second)), 1e-5)

    def test_metrics_and_paired_subject_uncertainty(self):
        sub, feat = masked_metrics([0.2, 0.8, 0.5], [0.4, 0.6, 0.4],
                                    np.array([0, 1, 0]), np.array([0, 0, 1]), 2, 2)
        overall = summary(sub, feat)
        self.assertAlmostEqual(overall["rmse"], np.sqrt(0.09 / 3))
        self.assertAlmostEqual(overall["mae"], 0.5 / 3)
        self.assertAlmostEqual(overall["bias"], -0.1 / 3)
        self.assertAlmostEqual(r2_scores(feat)[0], 1 - 0.08 / 0.18)
        self.assertTrue(np.isnan(r2_scores(feat)[1]))
        self.assertEqual(overall["cpg_r2_defined"], 1)
        self.assertAlmostEqual(relative_rmse(0.75, 1), 25)
        self.assertEqual(paired_rmse(sub, sub), (0, 0, 0))

    def test_control_is_reproducible_and_partition_specific(self):
        original = self.query.copy()
        original[0, 3] = np.nan
        matrix = Methylation(original, self.subjects, self.features)
        train = permute_columns(matrix, "train", 3)
        validation = permute_columns(matrix, "validation", 4)
        verify_marginals(matrix, train)
        verify_marginals(matrix, validation)
        np.testing.assert_array_equal(train.values, permute_columns(matrix, "train", 3).values)
        self.assertFalse(np.array_equal(train.values, validation.values, equal_nan=True))


if __name__ == "__main__":
    with threadpool_limits(1):
        unittest.main()
