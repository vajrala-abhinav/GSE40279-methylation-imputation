"""Generate and apply validation-only, paired artificial-missingness masks."""

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP

import numpy as np

from .feature_ranking import PANELS
from .loaders import Methylation
from .storage import digest, read_json, temporary_target, write_json


@dataclass(frozen=True)
class ValidationMask:
    hidden: np.ndarray
    sample_ids: tuple[str, ...]
    cpg_ids: tuple[str, ...]
    manifest: dict


@dataclass(frozen=True)
class GroundTruth:
    sample_ids: tuple[str, ...]
    cpg_ids: tuple[str, ...]
    sample_indices: np.ndarray
    cpg_indices: np.ndarray
    values: np.ndarray


def rate_name(rate):
    value = Decimal(str(rate)).normalize()
    if not value.is_finite() or not 0 < value < 1:
        raise ValueError(f"Masking rates must be fractions in (0, 1), got {rate!r}")
    return format(value, "f")


def mask_name(panel, rate, seed):
    if panel not in PANELS:
        raise ValueError(f"Unknown target panel {panel!r}")
    return f"validation_{panel}_p{rate_name(rate)}_s{int(seed)}"


def hidden_count(observed, rate):
    return int((Decimal(int(observed)) * Decimal(rate_name(rate))).to_integral_value(rounding=ROUND_HALF_UP))


def iter_mask_specs(config):
    seeds, rates = config["seeds"], config["rates"]
    if len(set(seeds)) != len(seeds) or not seeds or any(
        not isinstance(seed, int) or seed < 0 for seed in seeds
    ):
        raise ValueError("Mask seeds must be unique nonnegative integers")
    names = {rate_name(rate) for rate in rates}
    if len(names) != len(rates) or rate_name(config["primary_rate"]) not in names:
        raise ValueError("Use unique mask rates that include primary_rate")
    for panel in PANELS:
        for seed in seeds:
            for rate in rates:
                yield panel, seed, rate


def mask_paths(config):
    return [f"masks/{mask_name(panel, rate, seed)}.{suffix}"
            for panel, seed, rate in iter_mask_specs(config) for suffix in ("npy", "json")]


def freeze_masks(dataset, config):
    root = dataset.root
    list(iter_mask_specs(config))  # Validate the experiment grid before writing.
    split_path = root / "metadata" / "splits.csv"
    split_hash = digest(split_path)
    results = []
    for panel_index, (panel, feature_set) in enumerate(PANELS.items()):
        values = dataset.load_methylation("validation", feature_set)
        observed = np.flatnonzero(~np.isnan(values.values))
        if not len(observed):
            raise ValueError(f"Validation panel {panel} contains no observed beta values")
        feature_path = root / "features" / f"{feature_set}.txt"
        feature_hash = digest(feature_path)
        for seed in config["seeds"]:
            rng = np.random.default_rng(np.random.SeedSequence([seed, panel_index]))
            permuted = rng.permutation(observed)
            for rate in config["rates"]:
                count = hidden_count(len(observed), rate)
                bits = np.zeros(values.values.size, dtype=bool)
                bits[permuted[:count]] = True
                stem = mask_name(panel, rate, seed)
                path = root / "masks" / f"{stem}.npy"
                with temporary_target(path) as pending:
                    np.save(pending, np.packbits(bits, bitorder="little"), allow_pickle=False)
                manifest = {
                    "split": "validation", "target_panel": panel, "feature_set": feature_set,
                    "seed": seed, "panel_index": panel_index, "missingness": float(rate),
                    "observed_count": len(observed), "masked_count": count,
                    "realized_missingness": count / len(observed), "shape": list(values.values.shape),
                    "order": "C; sample rows in split-file order, CpGs in feature-file order; little bits",
                    "sample_id_source": {"path": split_path.relative_to(root).as_posix(),
                                         "sha256": split_hash, "filter": "split == validation"},
                    "cpg_id_source": {"path": feature_path.relative_to(root).as_posix(),
                                      "sha256": feature_hash},
                    "mask_file": path.relative_to(root).as_posix(), "sha256": digest(path),
                }
                write_json(root / "masks" / f"{stem}.json", manifest)
                results.append(manifest)
    return results


def load_mask(dataset, split, target_panel, missingness, seed):
    if split != "validation":
        raise ValueError("Only validation masks are prepared")
    stem = mask_name(target_panel, missingness, seed)
    root = dataset.root
    manifest = read_json(root / "masks" / f"{stem}.json")
    feature_set = PANELS[target_panel]
    if (manifest["split"], manifest["target_panel"], manifest["feature_set"],
            manifest["seed"], manifest["missingness"]) != (
                split, target_panel, feature_set, int(seed), float(missingness)):
        raise ValueError("Mask manifest does not describe the requested experiment")
    paths = ((root / "metadata" / "splits.csv", manifest["sample_id_source"]["sha256"]),
             (root / "features" / f"{feature_set}.txt", manifest["cpg_id_source"]["sha256"]),
             (root / "masks" / f"{stem}.npy", manifest["sha256"]))
    for path, expected in paths:
        if digest(path) != expected:
            raise ValueError(f"Mask integrity check failed for {path}")
    samples = tuple(dataset.load_metadata(split)["sample_id"])
    cpgs = dataset.load_feature_ids(feature_set)
    shape = (len(samples), len(cpgs))
    total = shape[0] * shape[1]
    packed = np.load(paths[-1][0], allow_pickle=False)
    if (list(shape) != manifest["shape"] or packed.shape != ((total + 7) // 8,)
            or packed.dtype != np.uint8):
        raise ValueError("Packed mask shape disagrees with frozen axes")
    hidden = np.unpackbits(packed, count=total, bitorder="little").reshape(shape).view(bool)
    if int(hidden.sum()) != manifest["masked_count"]:
        raise ValueError("Packed mask has the wrong masked count")
    hidden.flags.writeable = False
    return ValidationMask(hidden, samples, cpgs, manifest)


def _cell_indices(matrix, mask):
    if matrix.sample_ids != mask.sample_ids or mask.hidden.shape != (
        len(mask.sample_ids), len(mask.cpg_ids)
    ):
        raise ValueError("Validation mask rows do not align with this matrix")
    positions = {cpg: index for index, cpg in enumerate(matrix.cpg_ids)}
    try:
        target_columns = np.array([positions[cpg] for cpg in mask.cpg_ids], dtype=np.intp)
    except KeyError as exc:
        raise ValueError(f"Feature context lacks target CpG {exc.args[0]}") from exc
    rows, panel_columns = np.nonzero(mask.hidden)
    cols = target_columns[panel_columns]
    if np.isnan(matrix.values[rows, cols]).any():
        raise ValueError("Artificial mask intersects naturally missing values")
    return rows, cols, panel_columns


def apply_mask(matrix, mask):
    """Return a model-facing copy with artificial omissions and no held-out values."""
    rows, cols, _ = _cell_indices(matrix, mask)
    visible = matrix.values.copy(order="K")
    visible[rows, cols] = np.nan
    return Methylation(visible, matrix.sample_ids, matrix.cpg_ids)


def masked_truth(matrix, mask):
    """Evaluator-only extraction. Truth indices are relative to the mask's axes."""
    rows, cols, panel_columns = _cell_indices(matrix, mask)
    return GroundTruth(mask.sample_ids, mask.cpg_ids, rows, panel_columns, matrix.values[rows, cols])
