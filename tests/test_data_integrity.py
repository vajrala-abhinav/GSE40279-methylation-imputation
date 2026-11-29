"""Dataset integrity tests. No network or real subject records are required."""

import csv
import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.build_dataset import build_master, inspect_matrix
from src.data.controls import load_control, verify_marginals
from src.data.feature_ranking import rank_eligible, summarize_training
from src.data.geo import align_columns, read_metadata
from src.data.loaders import Dataset, Methylation
from src.data.masks import apply_mask, hidden_count, masked_truth
from src.data.pipeline import load_config, prepare
from src.data.splits import sample_splits
from src.data.storage import DIRECTORIES, digest
from synthetic_data import create_fixture, write_metadata


class DatasetIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(dir=os.environ.get("METHYLATION_TEST_TEMP"))
        cls.addClassCleanup(cls.temp.cleanup)
        cls.work = Path(cls.temp.name)
        cls.root = cls.work / "dataset"
        cls.config, cls.beta, cls.metadata, cls.metadata_rows, cls.samples, cls.cpgs, cls.values, cls.order = (
            create_fixture(cls.work, load_config())
        )
        cls.manifest = prepare(cls.root, cls.config, (cls.beta, cls.metadata))
        cls.dataset = Dataset(cls.root)
        cls.addClassCleanup(cls.dataset.close)

    def test_subject_alignment_and_orientation(self):
        expected = [self.samples[i] for i in self.order]
        self.assertEqual(tuple(expected), self.dataset.sample_ids)
        self.assertEqual(tuple(self.cpgs), self.dataset.load_feature_ids("master"))
        split = self.dataset.load_metadata("train")
        selected = [self.samples.index(sample) for sample in split["sample_id"]]
        view = self.dataset.load_methylation("train", "master")
        self.assertEqual(view.sample_ids, tuple(split["sample_id"]))
        self.assertEqual(view.values.dtype, np.float32)
        self.assertEqual(view.values.shape, (56, 64))
        np.testing.assert_array_equal(view.values, self.values[selected].astype(np.float32))
        requested = self.dataset.load_columns("train", [self.cpgs[4], self.cpgs[1]])
        self.assertEqual(requested.cpg_ids, (self.cpgs[4], self.cpgs[1]))
        np.testing.assert_array_equal(requested.values, view.values[:, [4, 1]])
        self.assertFalse(view.values.flags.writeable)

    def test_metadata_and_disjoint_subject_splits(self):
        parts = {split: self.dataset.load_metadata(split) for split in ("train", "validation", "test")}
        self.assertEqual({name: len(frame) for name, frame in parts.items()},
                         {"train": 56, "validation": 12, "test": 12})
        metadata = pd.concat(parts.values())
        self.assertEqual(len(set(metadata["subject_id"])), 80)
        self.assertEqual(set(metadata["sex"]), {"male", "female"})
        self.assertTrue(np.isfinite(metadata["age"]).all())
        self.assertTrue((metadata["age"] % 1 != 0).any())
        shuffled, _ = sample_splits(metadata.sample(frac=1, random_state=17), self.config["split"])
        self.assertEqual(shuffled.set_index("sample_id")["split"].to_dict(),
                         metadata.set_index("sample_id")["split"].to_dict())
        missing_sex = metadata.reset_index(drop=True).assign(sex="unknown")
        _, strategy = sample_splits(missing_sex, self.config["split"])
        self.assertNotIn("and sex", strategy)
        with self.assertRaises(PermissionError):
            self.dataset.load_methylation("test", "full")

    def test_reject_incomplete_duplicate_and_ambiguous_metadata(self):
        for field, value, pattern in [(2, self.samples[1], "Duplicate GEO"), (4, "age:", "Missing"),
                                      (6, "donor ID: D001", "repeated")]:
            rows = deepcopy(self.metadata_rows)
            rows[field][1] = value
            altered = self.work / f"metadata_error_{field}.gz"
            write_metadata(altered, rows)
            with self.assertRaisesRegex(ValueError, pattern):
                read_metadata(altered, "GSE40279")
        metadata, aliases, _ = read_metadata(self.metadata, "GSE40279")
        with self.assertRaisesRegex(ValueError, "Cannot uniquely map"):
            align_columns(["whole blood"], metadata, aliases)
        with self.assertRaisesRegex(ValueError, "lacks"):
            align_columns([self.samples[0]], metadata, aliases)
        with self.assertRaisesRegex(ValueError, "same GEO sample"):
            align_columns([self.samples[0], self.samples[0]], metadata, aliases)

    def test_training_only_ranking(self):
        changes = self.values.copy()
        masks = self.dataset.load_metadata("train")["sample_id"]
        train_rows = np.array([self.samples.index(s) for s in masks])
        nontraining = np.setdiff1d(np.arange(len(self.samples)), train_rows)
        changes[nontraining] = 0.98
        original = summarize_training(self.values, self.cpgs, train_rows, self.config["qc"])
        changed = summarize_training(changes, self.cpgs, train_rows, self.config["qc"])
        pd.testing.assert_frame_equal(rank_eligible(original), rank_eligible(changed))
        ranking = pd.read_csv(self.root / "features" / "training_ranking.csv")
        self.assertEqual(tuple(ranking["cpg_id"]), tuple(rank_eligible(original)["cpg_id"]))
        self.assertTrue(ranking["train_variance"].is_monotonic_decreasing)
        self.assertTrue(all(cpg not in set(ranking["cpg_id"]) for cpg in self.cpgs[1:4]))
        first = ranking.iloc[0]
        cpg = self.cpgs.index(first["cpg_id"])
        self.assertAlmostEqual(first["train_variance"], np.nanvar(self.values[train_rows, cpg], ddof=1))

    def test_exact_nesting(self):
        prefixes = [self.dataset.load_feature_ids(k) for k in ("top10k", "top75k", "top50pct", "full")]
        for a, b in zip(prefixes[:-1], prefixes[1:], strict=True):
            self.assertLess(len(a), len(b))
            self.assertEqual(a, b[:len(a)])
        self.assertEqual(len(prefixes[2]), len(prefixes[3]) // 2)

    def test_beta_validity_and_natural_missingness(self):
        master = np.load(self.root / "processed" / "methylation.npy", mmap_mode="r")
        self.assertTrue(np.isnan(master).any())
        observed = master[~np.isnan(master)]
        self.assertTrue(np.isfinite(observed).all())
        self.assertEqual((observed.min(), observed.max()), (0, 1))
        self.assertEqual(digest(self.root / "raw" / self.beta.name), digest(self.beta))
        base = self.work / "matrix_checks"
        base.mkdir()
        for directory in DIRECTORIES:
            (base / directory).mkdir()
        table = base / "bad.csv"
        with table.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(self.samples)  # GEO-style rows with an unlabelled probe field.
            writer.writerow([self.cpgs[0], "1.00000001", *(["0.4"] * 79)])
        self.assertEqual(inspect_matrix(table)[1], 1)
        with self.assertRaisesRegex(ValueError, "Invalid beta"):
            build_master(base, table, self.metadata, "GSE40279", "error")
        stats = build_master(base, table, self.metadata, "GSE40279", "as_missing")
        self.assertEqual(stats["invalid_beta_cells"], 1)
        self.assertTrue(np.isnan(np.load(base / "processed" / "methylation.npy")[0, 0]))
        with table.open("a", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerow([self.cpgs[0], *(["0.5"] * 80)])
        with self.assertRaisesRegex(ValueError, "Duplicate probe"):
            build_master(base, table, self.metadata, "GSE40279", "as_missing")

    def test_mask_reproducibility_and_truth_alignment(self):
        seed = self.config["masks"]["seeds"][0]
        masks = [self.dataset.load_mask("validation", "target10k", rate, seed)
                 for rate in self.config["masks"]["rates"]]
        small = self.dataset.load_methylation("validation", "top10k")
        large = self.dataset.load_methylation("validation", "full")
        observed = int((~np.isnan(small.values)).sum())
        selected = masks[1]
        self.assertEqual(int(selected.hidden.sum()), hidden_count(observed, 0.20))
        self.assertFalse(np.any(selected.hidden & np.isnan(small.values)))
        for lower, upper in zip(masks[:-1], masks[1:], strict=True):
            self.assertTrue(np.all(~lower.hidden | upper.hidden))
        np.testing.assert_array_equal(
            apply_mask(small, selected).values,
            apply_mask(large, selected).values[:, :len(small.cpg_ids)],
        )
        with self.assertRaisesRegex(ValueError, "lacks target"):
            apply_mask(small, self.dataset.load_mask("validation", "target75k", 0.2, seed))
        with self.assertRaisesRegex(ValueError, "validation masks"):
            self.dataset.load_mask("test", "target10k", 0.2, seed)
        reversed_rows = Methylation(small.values[::-1], small.sample_ids[::-1], small.cpg_ids)
        with self.assertRaisesRegex(ValueError, "rows do not align"):
            apply_mask(reversed_rows, selected)
        np.testing.assert_array_equal(
            self.dataset.load_masked_validation("full", "target10k", 0.20, seed).values,
            apply_mask(large, selected).values,
        )
        truth = masked_truth(large, selected)
        np.testing.assert_array_equal(truth.values, small.values[truth.sample_indices, truth.cpg_indices])
        next_seed = self.config["masks"]["seeds"][1]
        self.assertFalse(np.array_equal(selected.hidden,
                                       self.dataset.load_mask("validation", "target10k", 0.2, next_seed).hidden))
        from src.data.masks import freeze_masks
        before = {result: digest(result) for result in (self.root / "masks").glob("*.npy")}
        freeze_masks(self.dataset, self.config["masks"])
        self.assertEqual(before, {result: digest(result) for result in before})

    def test_negative_control_marginals_and_context_pairing(self):
        for split in ("train", "validation"):
            original = self.dataset.load_methylation(split, "full")
            shuffled = load_control(self.dataset, split, "full")
            verify_marginals(original, shuffled)
            self.assertFalse(np.array_equal(original.values, shuffled.values, equal_nan=True))
            selected = load_control(self.dataset, split, "top10k")
            np.testing.assert_array_equal(selected.values, shuffled.values[:, :len(selected.cpg_ids)])
            np.testing.assert_array_equal(
                original.values, self.dataset.load_methylation(split, "full").values)
        with self.assertRaises(ValueError):
            load_control(self.dataset, "test", "full")

    def test_report_integrity_and_restart(self):
        manifest = self.root / "dataset_manifest.json"
        first = manifest.stat().st_mtime_ns
        self.assertEqual(self.manifest["masks"]["count"], 40)
        for label in self.manifest["qc"]["figures"]:
            for extension in ("pdf", "png", "csv"):
                path = self.root / "qc" / f"{label}.{extension}"
                self.assertGreater(path.stat().st_size, 0)
        pca = pd.read_csv(self.root / "qc" / "pca_explained_variance.csv")
        self.assertAlmostEqual(pca["cumulative_fraction"].iloc[-1], 1)
        self.assertEqual(self.manifest, prepare(self.root, self.config, (self.beta, self.metadata)))
        self.assertEqual(first, manifest.stat().st_mtime_ns)
        mask = sorted((self.root / "masks").glob("*.npy"))[0]
        original = digest(mask)
        mask.write_bytes(b"corruption")
        prepare(self.root, self.config, (self.beta, self.metadata))
        self.assertEqual(original, digest(mask))


if __name__ == "__main__":
    unittest.main()
