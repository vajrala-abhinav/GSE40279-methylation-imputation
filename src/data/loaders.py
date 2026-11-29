"""Shared loaders that carry axis IDs with every methylation slice."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd

from .build_dataset import read_ids
from .feature_ranking import FEATURE_SETS, MASTER
from .splits import SPLITS
from .storage import data_root


@dataclass(frozen=True)
class Methylation:
    values: np.ndarray
    sample_ids: tuple[str, ...]
    cpg_ids: tuple[str, ...]

    def __post_init__(self):
        if self.values.shape != (len(self.sample_ids), len(self.cpg_ids)):
            raise ValueError("Methylation axes do not match the IDs")
        if len(set(self.sample_ids)) != len(self.sample_ids) or len(set(self.cpg_ids)) != len(self.cpg_ids):
            raise ValueError("Methylation axis IDs must be unique")


def select_rows_and_columns(matrix, rows, columns, block_size=4096):
    """Copy the requested slice only, reading the column-major file in sorted order."""
    values = np.empty((len(rows), len(columns)), dtype=np.float32, order="F")
    order = np.argsort(columns)
    for start in range(0, len(columns), block_size):
        destination = order[start:start + block_size]
        values[:, destination] = matrix[np.ix_(rows, columns[destination])]
    values.flags.writeable = False
    return values


class Dataset:
    """Access a prepared dataset. A split-specific slice contains no metadata columns."""

    def __init__(self, root=None, *, _building=False):
        self.root = data_root(override=root)
        if not _building and not (self.root / "dataset_manifest.json").is_file():
            raise FileNotFoundError(f"No completed dataset at {self.root}; run scripts/setup_dataset.py")
        self.sample_ids = read_ids(self.root / "processed" / "sample_ids.txt")
        self.probe_ids = read_ids(self.root / "processed" / "probe_ids.txt")
        self._metadata = pd.read_csv(self.root / "metadata" / "splits.csv", keep_default_na=False,
                                     dtype={"sample_id": str, "subject_id": str, "age": float})
        self._matrix = np.load(self.root / "processed" / "methylation.npy", mmap_mode="r",
                               allow_pickle=False)
        if (tuple(self._metadata["sample_id"]) != self.sample_ids
                or self._matrix.shape != (len(self.sample_ids), len(self.probe_ids))
                or self._matrix.dtype != np.float32):
            raise ValueError("Stored matrix axes do not match the frozen IDs and metadata")
        self._features = {MASTER: self.probe_ids}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        """Release the memory map before rebuilding or deleting the data directory."""
        self._matrix = None

    @cached_property
    def _probe_columns(self):
        return {probe: index for index, probe in enumerate(self.probe_ids)}

    def _rows(self, split):
        if split not in SPLITS:
            raise ValueError(f"Unknown subject split {split!r}. Choose from {SPLITS}")
        return np.flatnonzero(self._metadata["split"].to_numpy() == split)

    def load_metadata(self, split):
        """Return a copy of the requested split's metadata in master sample order."""
        return self._metadata.iloc[self._rows(split)].reset_index(drop=True)

    def load_feature_ids(self, feature_set):
        """Return a frozen ordered CpG prefix or all master probes for 'master'."""
        if feature_set not in (*FEATURE_SETS, MASTER):
            raise ValueError(f"Unknown feature set {feature_set!r}")
        if feature_set not in self._features:
            self._features[feature_set] = read_ids(self.root / "features" / f"{feature_set}.txt")
        return self._features[feature_set]

    def load_methylation(self, split, feature_set, *, allow_test=False):
        """Load a split by feature set. NaNs are retained and results are read-only."""
        return self.load_columns(split, self.load_feature_ids(feature_set), allow_test=allow_test)

    def load_columns(self, split, cpg_ids, *, allow_test=False):
        """Load explicitly ordered CpGs, avoiding a full-panel allocation when possible."""
        if split == "test" and not allow_test:
            raise PermissionError("Held-out methylation is locked. Explicitly authorize final evaluation.")
        cpg_ids = tuple(cpg_ids)
        rows = self._rows(split)
        columns = np.fromiter((self._probe_columns[cpg] for cpg in cpg_ids), dtype=np.intp)
        values = select_rows_and_columns(self._matrix, rows, columns)
        return Methylation(values, tuple(self.sample_ids[row] for row in rows), cpg_ids)

    def load_mask(self, split, target_panel, missingness, seed):
        """Load a frozen validation mask and its exact ordered IDs."""
        from .masks import load_mask

        return load_mask(self, split, target_panel, missingness, seed)

    def load_masked_validation(self, feature_set, target_panel, missingness, seed):
        """Return only the masked model input, without evaluator truth values."""
        from .masks import apply_mask

        mask = self.load_mask("validation", target_panel, missingness, seed)
        return apply_mask(self.load_methylation("validation", feature_set), mask)
