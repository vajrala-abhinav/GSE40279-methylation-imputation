"""Make an exact-size deterministic subject split from age and optional sex strata."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .storage import temporary_target

SPLITS = ("train", "validation", "test")


def partition_sizes(n, fractions):
    ratios = np.asarray(fractions, dtype=float)
    if ratios.shape != (3,) or np.any(ratios <= 0) or not np.isclose(ratios.sum(), 1):
        raise ValueError("Split fractions must be three positive values summing to 1")
    exact = n * ratios
    sizes = np.floor(exact).astype(int)
    remainder = n - int(sizes.sum())
    sizes[np.argsort(-(exact - sizes), kind="stable")[:remainder]] += 1
    if np.any(sizes < 1):
        raise ValueError("Too few subjects for three nonempty partitions")
    return sizes


def sample_splits(metadata, config):
    if metadata["sample_id"].duplicated().any() or metadata["subject_id"].duplicated().any():
        raise ValueError("Subject splits require unique subject and sample identifiers")
    if not np.isfinite(metadata["age"]).all():
        raise ValueError("Every sample must have a valid chronological age")
    sizes = partition_sizes(len(metadata), config["fractions"])
    seed = int(config["seed"])
    quantiles = int(config["age_quantiles"])
    if quantiles < 2:
        raise ValueError("split.age_quantiles must be at least 2")
    order = np.argsort(metadata["sample_id"].to_numpy(), kind="stable")
    ordered = metadata.iloc[order].reset_index(drop=True)
    positions = np.arange(len(ordered))
    known_sex = (ordered["sex"] != "unknown").all() and ordered["sex"].nunique() > 1
    candidates = []
    for bins in range(quantiles, 1, -1):
        age_bins = pd.qcut(ordered["age"], bins, labels=False, duplicates="drop")
        if age_bins.notna().all() and age_bins.nunique() > 1:
            age_strata = age_bins.astype(str)
            if known_sex:
                candidates.append((f"age-quantile ({age_bins.nunique()} bins) and sex",
                                   (age_strata + "|" + ordered["sex"]).to_numpy()))
            candidates.append((f"age-quantile ({age_bins.nunique()} bins)", age_strata.to_numpy()))

    for strategy, strata in candidates:
        groups, counts = np.unique(strata, return_counts=True)
        if (counts.min() * sizes.min()) < len(ordered) or len(groups) > sizes.min():
            continue
        try:
            train, held = train_test_split(positions, train_size=int(sizes[0]),
                                           stratify=strata, random_state=seed)
            val, test = train_test_split(held, train_size=int(sizes[1]),
                                         stratify=strata[held], random_state=seed + 1)
        except ValueError:
            continue
        parts = (train, val, test)
        if any(set(strata[part]) != set(groups) for part in parts):
            continue
        assignment = ordered.copy()
        assignment["split"] = ""
        assignment["stratum"] = strata
        for split, part in zip(SPLITS, parts, strict=True):
            assignment.loc[part, "split"] = split
        return assignment.iloc[np.argsort(order)].set_axis(metadata.index), strategy
    raise ValueError("No feasible age-quantile stratification. Inspect age coverage and partition sizes.")


def freeze_splits(root, config):
    metadata = pd.read_csv(root / "metadata" / "samples.csv", dtype=str, keep_default_na=False)
    metadata["age"] = pd.to_numeric(metadata["age"])
    assignment, strategy = sample_splits(metadata, config)
    with temporary_target(root / "metadata" / "splits.csv") as pending:
        assignment.to_csv(pending, index=False)
    return {"strategy": strategy, "counts": {name: int((assignment["split"] == name).sum())
                                            for name in SPLITS}}
