"""Exercise the train/validation-only boundary of the GEO restore."""

import gzip
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src.dae.restore import _download_metadata, _read_profiles


class RestoreGeoTests(unittest.TestCase):
    def test_beta_parser_reads_only_frozen_profile_values(self):
        # The invalid values would fail conversion if the parser accessed them.
        beta = StringIO(
            "ID_REF\tTRAIN_B\tHELD_OUT\tVALIDATION\tTRAIN_A\n"
            "cg00000022\t0.8\tunused\tunused\t0.9\n"
            "cg00000011\t0.3\tunused\t0.7\t0.4\n"
            "cg00000999\tunused\tunused\tunused\tunused\n"
            "cg00000033\tNA\tunused\t0.5\t0.6\n"
        )
        samples = {"train": ("GSM1", "GSM2"), "validation": ("GSM3",)}
        codes = {"GSM1": "TRAIN_A", "GSM2": "TRAIN_B", "GSM3": "VALIDATION"}
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "top75k_cpg_ids.txt").write_text("cg00000033\ncg00000011\n")
            (path / "cv_extra_cpg_ids.txt").write_text("cg00000022\n")
            _read_profiles(beta, path, samples, codes)
            train = np.load(path / "train.npy", allow_pickle=False)
            val = np.load(path / "validation.npy", allow_pickle=False)
            extra = np.load(path / "cv_extra_train.npy", allow_pickle=False)
        np.testing.assert_array_equal(train, np.array([[0.6, 0.4], [np.nan, 0.3]], dtype=np.float32))
        np.testing.assert_array_equal(val, np.array([[0.5, 0.7]], dtype=np.float32))
        np.testing.assert_array_equal(extra, np.array([[0.9], [0.8]], dtype=np.float32))
        self.assertTrue(train.flags.f_contiguous)

    def test_geodata_header_is_whitelisted_before_metadata_parsing(self):
        header = (
            '!Series_geo_accession\t"GSE40279"\n'
            '!Sample_geo_accession\t"GSM2"\t"GSM4"\t"GSM3"\t"GSM1"\n'
            '!Sample_source_name_ch1\t"TRAIN_B"\t"HELD_OUT"\t"VALIDATION"\t"TRAIN_A"\n'
            '!Sample_characteristics_ch1\t"age (y): 37"\t"age (y): unused"\t"age (y): 49"\t"age (y): 56"\n'
            '!Sample_characteristics_ch1\t"gender: M"\t"gender: unused"\t"gender: F"\t"gender: F"\n'
            '!series_matrix_table_begin\n'
        )
        response = BytesIO(gzip.compress(header.encode()))
        response.status = 200
        samples = {"train": ("GSM1", "GSM2"), "validation": ("GSM3",)}
        with TemporaryDirectory() as directory, patch("src.dae.restore.open_geo", return_value=response):
            path = Path(directory)
            codes = _download_metadata({"url": "fixture"}, samples, path / "filtered.tsv", path)
            self.assertEqual(codes, {"GSM1": "TRAIN_A", "GSM2": "TRAIN_B", "GSM3": "VALIDATION"})
            self.assertEqual((path / "train_metadata.csv").read_bytes(),
                             b"sample_id,subject_id,age,sex,split\n"
                             b"GSM1,GSM1,56.0,female,train\n"
                             b"GSM2,GSM2,37.0,male,train\n")
            self.assertNotIn("GSM4", (path / "filtered.tsv").read_text())


if __name__ == "__main__":
    unittest.main()
