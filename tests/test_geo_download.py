"""Exercise GEO acquisition without depending on external networking."""

import gzip
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data.geo import acquire, find_beta_url
from src.data.pipeline import load_config


class Response(io.BytesIO):
    def __init__(self, contents, expected_length=None, status=200):
        super().__init__(contents)
        self.status = status
        self.headers = {"Content-Length": str(len(contents) if expected_length is None else expected_length)}


class GeoDownloadTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root / "raw").mkdir()
        self.sources = load_config()["sources"]
        self.sources["beta_url"] = None
        self.index = self.sources["supplement_index"]
        self.beta_name = "GSE40279_average_beta.txt.gz"
        self.beta_url = self.index + self.beta_name
        self.beta_data = gzip.compress(b"beta bytes")
        self.meta_data = gzip.compress(b"series matrix bytes")

    def test_acquires_byte_exact_originals_once_and_detects_corruption(self):
        def response(url):
            if url == self.index:
                return Response((
                    f'<a href="{self.beta_name}">processed</a>'
                    '<a href="GSE40279_average_beta_GSM989827-GSM989990.txt.gz">part</a>'
                    '<a href="RAW.tar">raw</a>'
                ).encode())
            if url == self.beta_url:
                return Response(self.beta_data)
            if url == self.sources["metadata_url"]:
                return Response(self.meta_data)
            self.fail(f"Unexpected URL: {url}")

        with patch("src.data.geo.open_geo", side_effect=response) as fetch:
            beta, metadata, sources = acquire(self.root, self.sources)
            self.assertEqual(beta.read_bytes(), self.beta_data)
            self.assertEqual(metadata.read_bytes(), self.meta_data)
            self.assertEqual(sources["beta"]["url"], self.beta_url)
            self.assertEqual(sources["beta"]["bytes"], len(self.beta_data))
            self.assertEqual(fetch.call_count, 3)
            self.assertEqual(acquire(self.root, self.sources), (beta, metadata, sources))
            self.assertEqual(fetch.call_count, 3)
            beta.write_bytes(b"corruption")
            with self.assertRaisesRegex(ValueError, "recorded source or checksum"):
                acquire(self.root, self.sources)

    def test_rejects_ambiguous_listing(self):
        html = b'<a href="file_average_beta.txt.gz">one</a><a href="file_avg_beta.csv.gz">two</a>'
        with patch("src.data.geo.open_geo", return_value=Response(html)):
            with self.assertRaisesRegex(ValueError, "Expected one"):
                find_beta_url(self.index)

    def test_partial_download_is_not_accepted(self):
        self.sources["beta_url"] = self.beta_url
        with patch("src.data.geo.open_geo", return_value=Response(self.beta_data, len(self.beta_data) + 5)):
            with self.assertRaisesRegex(ValueError, "Incomplete download"):
                acquire(self.root, self.sources)
        self.assertFalse((self.root / "raw" / self.beta_name).exists())
        self.assertFalse(any((self.root / "raw").iterdir()))

    def test_unrequested_partial_response_is_not_accepted(self):
        self.sources["beta_url"] = self.beta_url
        with patch("src.data.geo.open_geo", return_value=Response(self.beta_data, status=206)):
            with self.assertRaisesRegex(ValueError, "Expected HTTP 200"):
                acquire(self.root, self.sources)
        self.assertFalse(any((self.root / "raw").iterdir()))
