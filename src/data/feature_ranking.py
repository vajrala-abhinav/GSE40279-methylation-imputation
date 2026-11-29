"""Training-only CpG summaries and strictly nested feature contexts."""

import math

import numpy as np
import pandas as pd

from .build_dataset import CPG, read_ids
from .storage import temporary_target, write_json

MASTER = "master"
FEATURE_SETS = ("top10k", "top75k", "top50pct", "full")
PANELS = {"target10k": "top10k", "target75k": "top75k"}


def summarize_training(matrix, probe_ids, train_rows, config, block_size=4096):
    cutoff = float(config["maximum_missing_fraction"])
    minimum = int(config["minimum_observed"])
    variance_floor = float(config["minimum_sample_variance"])
    if not 0 <= cutoff <= 1 or minimum < 2 or variance_floor < 0 or not math.isfinite(variance_floor):
        raise ValueError("Invalid CpG QC thresholds")
    if len(train_rows) < minimum:
        raise ValueError("Training sample count is below qc.minimum_observed")
    if len(set(probe_ids)) != len(probe_ids):
        raise ValueError("Duplicate probe IDs")
    observed = np.empty(len(probe_ids), dtype=np.int32)
    means = np.full(len(probe_ids), np.nan)
    variances = np.full(len(probe_ids), np.nan)
    for start in range(0, len(probe_ids), block_size):
        stop = min(start + block_size, len(probe_ids))
        slab = matrix[train_rows, start:stop].astype(np.float64)
        valid = ~np.isnan(slab)
        if np.any(valid & ((slab < 0) | (slab > 1) | ~np.isfinite(slab))):
            raise ValueError("Master matrix contains a nonmissing invalid training beta")
        count = valid.sum(axis=0)
        totals = np.where(valid, slab, 0).sum(axis=0)
        mean = np.divide(totals, count, out=np.full(len(count), np.nan), where=count > 0)
        centered = np.where(valid, slab - mean, 0)
        variance = np.divide(np.square(centered).sum(axis=0), count - 1,
                             out=np.full(len(count), np.nan), where=count > 1)
        observed[start:stop], means[start:stop], variances[start:stop] = count, mean, variance
    missing = 1 - observed / len(train_rows)
    is_cpg = np.fromiter((CPG.fullmatch(probe) is not None for probe in probe_ids), dtype=bool)
    return pd.DataFrame({
        "cpg_id": probe_ids, "train_observed": observed, "train_mean": means,
        "train_variance": variances, "train_missing_fraction": missing,
        "is_cpg": is_cpg, "passes_missingness": (len(train_rows) - observed) <= cutoff * len(train_rows),
        "passes_observed_count": observed >= minimum, "passes_variance": variances > variance_floor,
    })


def rank_eligible(summary):
    flags = ["is_cpg", "passes_missingness", "passes_observed_count", "passes_variance"]
    ranking = summary.loc[summary[flags].all(axis=1), [
        "cpg_id", "train_variance", "train_mean", "train_missing_fraction", "train_observed"
    ]].sort_values(["train_variance", "cpg_id"], ascending=[False, True]).reset_index(drop=True)
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    return ranking


def feature_sizes(eligible, config):
    fraction = float(config["fraction"])
    if not 0 < fraction < 1:
        raise ValueError("features.fraction must lie strictly between 0 and 1")
    sizes = [int(config["small_count"]), int(config["common_count"]),
             math.floor(eligible * fraction), eligible]
    if not 0 < sizes[0] < sizes[1] < sizes[2] < sizes[3]:
        raise ValueError(f"Eligible CpGs ({eligible}) cannot support four strict nested prefixes: {sizes}")
    return dict(zip(FEATURE_SETS, sizes, strict=True))


def freeze_features(root, qc, config):
    matrix = np.load(root / "processed" / "methylation.npy", mmap_mode="r", allow_pickle=False)
    ids = read_ids(root / "processed" / "probe_ids.txt")
    split = pd.read_csv(root / "metadata" / "splits.csv")
    train_rows = np.flatnonzero(split["split"].to_numpy() == "train")
    summary = summarize_training(matrix, ids, train_rows, qc)
    ranking = rank_eligible(summary)
    sizes = feature_sizes(len(ranking), config)
    for name, size in sizes.items():
        with temporary_target(root / "features" / f"{name}.txt") as pending:
            pending.write_text("\n".join(ranking["cpg_id"].iloc[:size]) + "\n", encoding="utf-8")
    for path, table in [(root / "qc" / "training_probe_qc.csv", summary),
                        (root / "features" / "training_ranking.csv", ranking)]:
        with temporary_target(path) as pending:
            table.to_csv(pending, index=False)
    for name, size in sizes.items():
        if read_ids(root / "features" / f"{name}.txt") != tuple(ranking["cpg_id"][:size]):
            raise RuntimeError(f"Feature list for {name} failed prefix verification")
    write_json(root / "features" / "definitions.json", {
        "sizes": sizes, "target_panels": PANELS, "ordering": "descending training ddof=1 variance, then CpG ID",
        "half_rounding": "floor", "qc": qc,
    })
    return {"eligible_cpgs": len(ranking), "feature_sizes": sizes}
