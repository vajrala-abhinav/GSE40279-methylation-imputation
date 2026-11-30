"""Synthetic export, leakage, checkpoint, and end-to-end DAE smoke tests."""

import gzip
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.dae.data import config_from, export_package, extract_package, zip_package
from src.data.loaders import Dataset
from src.data.pipeline import load_config, prepare
from src.data.storage import digest, read_json, write_json
from src.experiments.design import MaskCase
from synthetic_data import create_fixture

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from src.dae.model import DenoisingAutoencoder, corrupt, fit, predict, save_state, visible_inputs
    from src.dae.report import make_reports
    from src.dae.run import DAEExperiments, run_info


@unittest.skipUnless(HAS_TORCH, "PyTorch is optional for the CPU and dataset-only workflow")
class ColabDAETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.directory = Path(temporary.name)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        cls.device = torch.device(os.environ.get("DAE_SMOKE_DEVICE", "cpu"))
        if cls.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Synthetic CUDA smoke was requested but CUDA is unavailable")
        config, beta, metadata, *_ = create_fixture(cls.directory, load_config())
        config["masks"]["seeds"] = [40279, 40280]
        cls.root = cls.directory / "source"
        prepare(cls.root, config, (beta, metadata))
        cls.config = config_from()
        cls.config["cv"].update(min_epochs=1, max_epochs=2, patience=1, inner_fraction=0.25)
        cls.config["training"].update(batch_size=12, checkpoint_every=1)
        cls.config["bootstrap_repetitions"] = 25
        cls.config["architectures"] = {
            key: [dict(name="small_smoke", hidden=6, bottleneck=2, dropout=0.1, weight_decay=0.001),
                  dict(name="alt_smoke", hidden=8, bottleneck=3, dropout=0.1, weight_decay=0.001)]
            for key in ("top10k", "top75k")
        }
        original_columns = Dataset.load_columns
        original_metadata = Dataset.load_metadata

        def columns(dataset, split, *args, **kwargs):
            if split == "test":
                raise AssertionError("Export accessed held-out methylation")
            return original_columns(dataset, split, *args, **kwargs)

        def info(dataset, split):
            if split == "test":
                raise AssertionError("Export accessed held-out metadata")
            return original_metadata(dataset, split)

        with patch.object(Dataset, "load_columns", columns), patch.object(Dataset, "load_metadata", info):
            exported = export_package(cls.root, cls.directory / "export", cls.config)
        cls.archive = zip_package(exported, cls.directory / "export.zip")
        cls.data = extract_package(cls.archive, cls.directory / "local_cache", cls.config)

    def test_export_is_nested_and_masks_match_original(self):
        self.assertEqual(self.data.manifest["partitions"], {"train": 56, "validation": 12})
        self.assertEqual(self.data.sizes, {"top10k": 8, "top75k": 16})
        self.assertGreater(len(self.data.extra_ids), 0)
        with ZipFile(self.archive) as archive:
            self.assertTrue(all("test" not in name for name in archive.namelist()))
        with Dataset(self.root) as dataset:
            self.assertEqual(self.data.cpg_ids[:8], dataset.load_feature_ids("top10k"))
            for rate, seed in self.data._masks:
                np.testing.assert_array_equal(self.data._masks[rate, seed],
                                              dataset.load_mask("validation", "target10k", rate, seed).hidden)
        for i, fold in enumerate(self.data.folds, 1):
            self.assertFalse(set(fold["fit"]).intersection(fold["held"]))
            small, ids_small = self.data.cv_values(i, "top10k", fold["held"])
            common, ids_common = self.data.cv_values(i, "top75k", fold["held"])
            self.assertEqual(ids_small, ids_common[:8])
            np.testing.assert_array_equal(small, common[:, :8])

    def test_mask_boundary_and_loss_eligibility(self):
        rng = np.random.default_rng(17)
        original = rng.uniform(0, 1, (4, 16)).astype(np.float32)
        original[0, 0] = np.nan
        subjects = tuple(f"sample{i}" for i in range(4))
        cpgs = self.data.cpg_ids[:8]
        hidden = np.zeros((4, 8), dtype=bool)
        hidden[:, 1:3] = True
        case = MaskCase.create(subjects, cpgs, original[:, :8], 1, 0.2, hidden)
        changed = original.copy()
        changed[:, :8][hidden] = 1 - changed[:, :8][hidden]
        other = MaskCase.create(subjects, cpgs, changed[:, :8], 1, 0.2, hidden)
        settings = self.config["architectures"]["top75k"][0]
        network = DenoisingAutoencoder(16, settings, np.ones(16, dtype=np.float32) * 0.5).to(self.device)
        first = predict(network, case.mask(original, subjects, cpgs), case, 2, self.device)
        second = predict(network, other.mask(changed, subjects, cpgs), other, 2, self.device)
        np.testing.assert_array_equal(first, second)
        with self.assertRaisesRegex(ValueError, "Unmasked target"):
            predict(network, original, case, 2, self.device)
        inputs = torch.tensor(original, device=self.device)
        torch_hidden = corrupt(inputs, 8, 0.99, False, torch.Generator(device=self.device).manual_seed(7))
        centered, natural, artificial = visible_inputs(inputs, torch_hidden, network.means)
        self.assertFalse(bool(artificial[:, 8:].any()))
        self.assertFalse(bool((natural & artificial).any()))
        self.assertTrue(bool(natural[0, 0]))
        self.assertTrue(bool((centered[artificial] == 0).all()))

    def test_interrupted_fit_resumes_exactly(self):
        inputs = np.asarray(self.data.values["train"][:8, :8])
        arch = self.config["architectures"]["top10k"][0]
        settings = self.config["training"]
        folder = self.directory / "interrupt"
        args = inputs, self.data.cpg_ids[:8], 8, arch, settings, self.device, 101

        def interrupt(path, state):
            save_state(path, state)
            if path.name == "progress.pt":
                raise RuntimeError("simulated session interruption")

        with patch("src.dae.model.save_state", side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, "simulated session interruption"):
                fit(*args, folder, 2)
        resumed, recovery = fit(*args, folder, 2)
        original, straight = fit(*args, self.directory / "uninterrupted", 2)
        self.assertEqual(recovery["history"], straight["history"])
        for name, value in resumed.state_dict().items():
            torch.testing.assert_close(value, original.state_dict()[name], rtol=0, atol=0)

    def test_complete_synthetic_run_and_resume(self):
        output = self.directory / "synthetic_run"
        output.mkdir()
        fingerprint = run_info(self.data, self.config, self.device)
        write_json(output / "run_manifest.json", fingerprint.manifest)
        runner = DAEExperiments(self.data, self.config, output, self.device)
        runner.cross_validate()
        chosen = runner.select()
        runner.validate(chosen)
        make_reports(runner, chosen)
        self.assertEqual(len(runner.store.records()), 45)
        self.assertIn("SYNTHETIC SMOKE ONLY", (output / "DAE_RESULTS.md").read_text())
        self.assertTrue((output / "figures" / "training_loss.pdf").is_file())
        self.assertEqual(len(list((output / "figures").glob("*.png"))), 10)
        cases = pd.read_csv(output / "feature_scale_comparison.csv")
        self.assertEqual(set(cases["feature_count"]), {8, 16})
        self.assertEqual(set(cases["target_panel"]), {"target10k"})
        self.assertEqual(cases["baseline_rmse"].nunique(), 1)
        with gzip.open(output / "validation_predictions.csv.gz", "rt") as stream:
            predictions = pd.read_csv(stream)
        self.assertEqual(set(predictions["sample_id"]), set(self.data.ids["validation"]))
        self.assertTrue(set(predictions["cpg_id"]) <= set(self.data.cpg_ids[:8]))
        checkpoints = {p: digest(p) for p in (output / "training").rglob("model.pt")}
        results = {p: digest(p) for p in (output / "runs").glob("*.npz")}
        runner.cross_validate()
        runner.validate(runner.select())
        make_reports(runner, chosen)
        self.assertEqual(checkpoints, {p: digest(p) for p in checkpoints})
        self.assertEqual(results, {p: digest(p) for p in results})
        self.assertEqual(len(read_json(output / "report_manifest.json")["files"]), 43)


if __name__ == "__main__":
    unittest.main()
