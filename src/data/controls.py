"""On-demand negative controls with stable independent per-CpG permutations."""

import hashlib

import numpy as np

from .loaders import Methylation
from .storage import read_json, write_json


def freeze_controls(root, config):
    seeds = {split: config[f"{split}_seed"] for split in ("train", "validation")}
    if any(not isinstance(seed, int) or seed < 0 for seed in seeds.values()) or len(set(seeds.values())) != 2:
        raise ValueError("Train and validation shuffle seeds must be distinct nonnegative integers")
    spec = {
        "seeds": seeds, "algorithm": "sha256(split + NUL + seed + NUL + CpG ID), first 128 bits; PCG64",
        "permutation": "observed values only within each CpG and split",
        "natural_missingness": "original missing positions preserved to support paired masks",
    }
    write_json(root / "controls" / "generator.json", spec)
    return spec


def permute_columns(matrix, split, seed):
    if split not in {"train", "validation"}:
        raise ValueError("Negative controls are available only for training and validation")
    values = matrix.values.copy(order="F")
    for position, cpg in enumerate(matrix.cpg_ids):
        column = values[:, position]
        observed = ~np.isnan(column)
        key = hashlib.sha256(f"{split}\0{seed}\0{cpg}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(key[:16], "little"))
        column[observed] = rng.permutation(column[observed])
    values.flags.writeable = False
    return Methylation(values, matrix.sample_ids, matrix.cpg_ids)


def load_control(dataset, split, feature_set):
    """Regenerate any feature context without storing a duplicate methylome."""
    seeds = read_json(dataset.root / "controls" / "generator.json")["seeds"]
    if split not in seeds:
        raise ValueError("Negative controls are available only for training and validation")
    cpgs = dataset.load_feature_ids(feature_set)
    samples = tuple(dataset.load_metadata(split)["sample_id"])
    values = np.empty((len(samples), len(cpgs)), dtype=np.float32, order="F")
    for start in range(0, len(cpgs), 4096):
        stop = min(start + 4096, len(cpgs))
        block = dataset.load_columns(split, cpgs[start:stop])
        values[:, start:stop] = permute_columns(block, split, seeds[split]).values
    values.flags.writeable = False
    return Methylation(values, samples, cpgs)


def verify_marginals(original, shuffled):
    if original.sample_ids != shuffled.sample_ids or original.cpg_ids != shuffled.cpg_ids:
        raise ValueError("Shuffled axes differ from original axes")
    for position, cpg in enumerate(original.cpg_ids):
        a, b = original.values[:, position], shuffled.values[:, position]
        observed = ~np.isnan(a)
        if not np.array_equal(observed, ~np.isnan(b)) or not np.array_equal(
            np.sort(a[observed]), np.sort(b[observed])
        ):
            raise ValueError(f"Shuffle does not preserve observed values and missingness for {cpg}")
