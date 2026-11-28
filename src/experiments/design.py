"""Frozen CV design, training-only ranking, and shared paired mask cases."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.data.feature_ranking import FEATURE_SETS, feature_sizes, rank_eligible, summarize_training
from src.data.loaders import select_rows_and_columns
from src.data.masks import hidden_count, mask_paths
from src.data.storage import file_record, read_json, temporary_target, write_json


def verify_dataset(dataset):
    manifest = read_json(dataset.root / "dataset_manifest.json")
    if manifest["accession"] != "GSE40279" or manifest["provenance"] != "geo_download":
        raise ValueError("A completed official GEO dataset is required for CPU experiments")
    for source in manifest["sources"].values():
        path = dataset.root / source["path"]
        if file_record(path) != {key: source[key] for key in ("bytes", "sha256")}:
            raise ValueError(f"Official source integrity mismatch: {path}")
    hashes = manifest["artifacts"]
    inputs = ["processed/methylation.npy", "processed/sample_ids.txt", "processed/probe_ids.txt",
              "metadata/splits.csv", "features/training_ranking.csv", "features/definitions.json",
              "controls/generator.json", *[f"features/{name}.txt" for name in FEATURE_SETS],
              *mask_paths(manifest["config"]["masks"])]
    for name in inputs:
        if file_record(dataset.root / name) != hashes[name]:
            raise ValueError(f"Frozen artifact integrity mismatch: {name}")
    parts = [dataset.load_metadata(split) for split in ("train", "validation", "test")]
    subjects = pd.concat(parts)
    if (subjects["sample_id"].duplicated().any() or subjects["subject_id"].duplicated().any()
            or not np.isfinite(subjects["age"]).all() or set(subjects["sample_id"]) != set(dataset.sample_ids)
            or [len(part) for part in parts] != [manifest["splits"]["counts"][split]
                                                 for split in ("train", "validation", "test")]):
        raise ValueError("Frozen subjects or age metadata do not align")
    rank = tuple(pd.read_csv(dataset.root / "features" / "training_ranking.csv")["cpg_id"])
    sizes = feature_sizes(len(rank), manifest["config"]["features"])
    for name, size in sizes.items():
        if dataset.load_feature_ids(name) != rank[:size]:
            raise ValueError(f"Broken frozen CpG prefix: {name}")
    print(f"Verified official data, {len(parts[0])}/{len(parts[1])}/{len(parts[2])} subjects, "
          f"and frozen masks/context hashes", flush=True)
    return manifest


def split_folds(metadata, folds, seed, quantiles):
    if metadata["subject_id"].duplicated().any() or not (metadata["split"] == "train").all():
        raise ValueError("CV requires distinct subjects from the frozen training partition only")
    order = np.argsort(metadata["sample_id"].to_numpy(), kind="stable")
    age = metadata["age"].to_numpy()[order]
    for bins in range(quantiles, 1, -1):
        labels = np.asarray(pd.qcut(age, bins, labels=False, duplicates="drop"))
        if np.isfinite(labels).all() and len(np.unique(labels)) >= 2:
            if np.unique(labels, return_counts=True)[1].min() >= folds:
                splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
                return [(np.sort(order[fit]), np.sort(order[held]))
                        for fit, held in splitter.split(order, labels)], len(np.unique(labels))
    raise ValueError("Too few subjects per age quantile to make balanced CV folds")


def save_npz(path, **arrays):
    with temporary_target(path) as pending:
        np.savez(pending, **arrays)


@dataclass(frozen=True)
class MaskCase:
    sample_ids: tuple
    cpg_ids: tuple
    row: np.ndarray
    col: np.ndarray
    truth: np.ndarray

    @classmethod
    def create(cls, sample_ids, cpg_ids, matrix, seed, rate, frozen=None):
        if frozen is None:
            observed = np.flatnonzero(np.isfinite(matrix))
            rng = np.random.default_rng(seed)
            hidden = np.sort(rng.choice(observed, hidden_count(len(observed), rate), replace=False))
            row, col = np.unravel_index(hidden, matrix.shape)
        else:
            row, col = np.nonzero(frozen)
        truth = matrix[row, col]
        if not len(truth) or not np.isfinite(truth).all():
            raise ValueError("A shared mask intersects natural missingness or has no masked cells")
        return cls(tuple(sample_ids), tuple(cpg_ids), row.astype(np.int32), col.astype(np.int32), truth)

    def mask(self, values, sample_ids, cpg_prefix):
        if tuple(sample_ids) != self.sample_ids or tuple(cpg_prefix) != self.cpg_ids:
            raise ValueError("Shared mask axes do not match the model context")
        if not np.array_equal(values[self.row, self.col], self.truth):
            raise ValueError("Masked truth and query are misaligned")
        visible = values.copy(order="K")
        visible[self.row, self.col] = np.nan
        return visible


class Design:
    def __init__(self, dataset, manifest, config, out, signature):
        self.dataset = dataset
        self.manifest = manifest
        self.config = config
        self.out = out
        self.signature = signature
        self.training = dataset.load_metadata("train")

    @cached_property
    def master(self):
        return self.dataset.load_methylation("train", "master")

    def verify_training_ranking(self):
        path = self.out / "training_ranking_verified.json"
        if path.exists() and read_json(path)["signature"] == self.signature:
            return
        training = self.master
        ranked = self.rank(np.arange(len(training.sample_ids)))
        if tuple(ranked["cpg_id"]) != self.dataset.load_feature_ids("full"):
            raise ValueError("Current training-only ranking differs from the frozen ranking")
        write_json(path, {"signature": self.signature, "eligible": len(ranked),
                          "training_subjects": len(training.sample_ids)})

    def rank(self, rows):
        return rank_eligible(summarize_training(self.master.values, self.master.cpg_ids, rows,
                                               self.manifest["config"]["qc"]))

    def folds(self, k):
        splits, bins = split_folds(self.training, k, self.config["fold_seed"] + k,
                                   self.config["age_quantiles"])
        assignments = []
        for i, (fit, held) in enumerate(splits, 1):
            if np.intersect1d(fit, held).size:
                raise RuntimeError("Overlapping training and held-out folds")
            frame = self.training.iloc[held][["sample_id", "subject_id", "age", "sex"]].assign(
                folds=k, fold=i, age_strata=bins)
            assignments.append(frame)
        table = pd.concat(assignments).sort_values("sample_id")
        if len(table) != len(self.training) or table["sample_id"].duplicated().any():
            raise RuntimeError("Every training subject must have exactly one OOF assignment")
        with temporary_target(self.out / f"cv_{k}fold_assignments.csv") as pending:
            table.to_csv(pending, index=False)
        return splits

    def fold_data(self, k, i, fit, held):
        directory = self.out / "folds" / f"cv{k}_fold{i}"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "training_ranking.npz"
        stamp = directory / "training_ranking.json"
        if not (stamp.exists() and path.exists() and
                read_json(stamp) == {"signature": self.signature, "artifact": file_record(path)}):
            ranked = self.rank(fit)
            save_npz(path, cpg_ids=ranked["cpg_id"].to_numpy(dtype=str),
                     variance=ranked["train_variance"].to_numpy(), means=ranked["train_mean"].to_numpy(),
                     missing_fraction=ranked["train_missing_fraction"].to_numpy())
            write_json(stamp, {"signature": self.signature, "artifact": file_record(path)})
        with np.load(path, allow_pickle=False) as archive:
            ranked_ids = archive["cpg_ids"]
        sizes = feature_sizes(len(ranked_ids), self.manifest["config"]["features"])
        columns = np.fromiter((self.dataset._probe_columns[cpg] for cpg in ranked_ids), dtype=np.intp)
        targets = sizes["top10k"]
        subjects = tuple(self.master.sample_ids[row] for row in held)
        target_values = select_rows_and_columns(self.master.values, held, columns[:targets])
        seed = self.config["fold_mask_seed"] + k * 100 + i
        rate = self.manifest["config"]["masks"]["primary_rate"]
        case = MaskCase.create(subjects, ranked_ids[:targets], target_values, seed, rate)
        return columns, ranked_ids, sizes, case, seed
