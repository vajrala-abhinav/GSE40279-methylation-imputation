"""Build and validate a portable, train/validation-only DAE export."""

import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import yaml

from src.data.build_dataset import read_ids
from src.data.feature_ranking import rank_eligible, summarize_training
from src.data.loaders import Dataset, select_rows_and_columns
from src.data.masks import hidden_count, mask_name
from src.data.storage import PROJECT, data_root, file_record, pipeline_lock, read_json, temporary_target, write_json
from src.experiments.design import MaskCase, split_folds

DEFAULT_CONFIG = PROJECT / "config" / "dae.yaml"
CONTEXTS = ("top10k", "top75k")
PARTITIONS = ("train", "validation")


def config_from(path=DEFAULT_CONFIG):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if set(config["architectures"]) != set(CONTEXTS) or config["cv"]["folds"] < 2:
        raise ValueError("Configure both contexts and at least two CV folds")
    if not 0 < config["cv"]["inner_fraction"] < 0.5:
        raise ValueError("Inner early-stopping fraction must be between zero and one half")
    return config


def fold_definition(cv):
    return {k: cv[k] for k in ("folds", "fold_seed", "mask_seed", "age_quantiles")}


def _write_ids(path, ids):
    path.write_text("".join(f"{value}\n" for value in ids), encoding="utf-8")


def _verify_source(dataset, source, masks):
    """Hash index and mask inputs while the master stays memory-mapped."""
    files = ["processed/sample_ids.txt", "processed/probe_ids.txt",
             "metadata/splits.csv", "features/top10k.txt", "features/top75k.txt", "controls/generator.json"]
    for name in masks:
        files.extend((f"masks/{name}.npy", f"masks/{name}.json"))
    for name in files:
        if file_record(dataset.root / name) != source["artifacts"][name]:
            raise ValueError(f"Frozen source artifact changed: {name}")


def _write_export(dataset, target, source, config, provenance):
    mask_spec = source["config"]["masks"]
    names = [mask_name("target10k", rate, seed) for rate in mask_spec["rates"] for seed in mask_spec["seeds"]]
    _verify_source(dataset, source, names)
    small, common = (dataset.load_feature_ids(context) for context in CONTEXTS)
    if small != common[:len(small)] or not small or len(small) >= len(common):
        raise ValueError("The 10k CpGs must be a strict prefix of the 75k context")
    if source["provenance"] == "geo_download" and (len(small), len(common)) != (10000, 75000):
        raise ValueError("Official export requires exactly 10,000 and 75,000 features")
    _write_ids(target / "top75k_cpg_ids.txt", common)

    for split in PARTITIONS:
        matrix = dataset.load_methylation(split, "top75k")
        info = dataset.load_metadata(split)
        if matrix.sample_ids != tuple(info["sample_id"]) or len(info) != source["splits"]["counts"][split]:
            raise ValueError(f"{split} metadata and source rows disagree")
        info[["sample_id", "subject_id", "age", "sex", "split"]].to_csv(target / f"{split}_metadata.csv", index=False)
        _write_ids(target / f"{split}_sample_ids.txt", matrix.sample_ids)
        np.save(target / f"{split}.npy", matrix.values, allow_pickle=False)
    del matrix

    masks = target / "masks"
    masks.mkdir()
    for name in names:
        for ext in ("npy", "json"):
            shutil.copyfile(dataset.root / "masks" / f"{name}.{ext}", masks / f"{name}.{ext}")

    cv = config["cv"]
    train_metadata = dataset.load_metadata("train")
    folds, bins = split_folds(train_metadata, cv["folds"], cv["fold_seed"] + cv["folds"], cv["age_quantiles"])
    train_master = dataset.load_methylation("train", "master")
    rankings = []
    for i, (fit, held) in enumerate(folds, 1):
        result = rank_eligible(summarize_training(train_master.values, train_master.cpg_ids, fit,
                                                  source["config"]["qc"]))
        if len(result) < len(common):
            raise ValueError(f"CV fold {i} has only {len(result)} eligible CpGs")
        rankings.append(tuple(result["cpg_id"].iloc[:len(common)]))
        print(f"Exported fold {i} ranking from its {len(fit)} fit subjects", flush=True)
    extras = tuple(sorted(set().union(*rankings).difference(common)))
    _write_ids(target / "cv_extra_cpg_ids.txt", extras)
    indexes = np.fromiter((dataset._probe_columns[cpg] for cpg in extras), dtype=np.intp)
    extra_matrix = select_rows_and_columns(train_master.values, np.arange(len(train_master.sample_ids)), indexes)
    np.save(target / "cv_extra_train.npy", extra_matrix, allow_pickle=False)
    union = {cpg: i for i, cpg in enumerate(common + extras)}
    fold_columns = np.asarray([[union[cpg] for cpg in ranking] for ranking in rankings], dtype=np.int32)
    np.save(target / "cv_context_columns.npy", fold_columns, allow_pickle=False)
    write_json(target / "folds.json", {"age_strata": bins, "design": fold_definition(cv),
               "folds": [{"fit": fit.tolist(), "held": held.tolist(),
                          "seed": cv["mask_seed"] + cv["folds"] * 100 + i}
                         for i, (fit, held) in enumerate(folds, 1)]})
    manifest = {
        "schema": 1, "dataset": source["accession"], "provenance": source["provenance"],
        "source_manifest": provenance, "source_files": source["sources"],
        "partitions": {part: source["splits"]["counts"][part] for part in PARTITIONS},
        "feature_sizes": dict(zip(CONTEXTS, (len(small), len(common)), strict=True)),
        "cv_extra_training_columns": len(extras), "panel": "target10k",
        "fold_design": fold_definition(cv), "masks": mask_spec, "control_seeds": source["controls"]["seeds"],
        "feature_selection": "global frozen ranking for refit; fold-fit-only ranking for CV",
        "files": {file.relative_to(target).as_posix(): file_record(file) for file in target.rglob("*") if file.is_file()},
    }
    write_json(target / "manifest.json", manifest)


def export_package(root, destination, config):
    destination = data_root(override=destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with pipeline_lock(destination.parent / f".{destination.name}.lock"), Dataset(root) as dataset:
        source_path = dataset.root / "dataset_manifest.json"
        source = read_json(source_path)
        provenance = file_record(source_path)
        if destination.exists():
            existing = ColabData(destination, config)
            if existing.manifest["source_manifest"] != provenance:
                raise ValueError("Export path already contains a package from a different dataset manifest")
            return destination
        with TemporaryDirectory(prefix=".dae-export-", dir=destination.parent) as work:
            target = Path(work) / "export"
            target.mkdir()
            _write_export(dataset, target, source, config, provenance)
            ColabData(target, config)
            target.replace(destination)
    return destination


def zip_package(directory, path):
    path = data_root(override=path)
    if directory == path or directory in path.parents:
        raise ValueError("Place the archive beside the export directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    with temporary_target(path) as pending, ZipFile(pending, "w", ZIP_DEFLATED, compresslevel=3) as archive:
        for name in ("manifest.json", *sorted(read_json(directory / "manifest.json")["files"])):
            archive.write(directory / name, arcname=name)
    return path


def extract_package(path, destination, config):
    if destination.exists():
        existing = ColabData(destination, config)
        with ZipFile(path) as archive:
            if json.loads(archive.read("manifest.json")) != existing.manifest:
                raise ValueError(f"An export from a different ZIP is cached at {destination}")
        return existing
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".dae-import-", dir=destination.parent) as work:
        temporary = Path(work) / "export"
        temporary.mkdir()
        with ZipFile(path) as archive:
            for member in archive.infolist():
                entry = Path(member.filename)
                if entry.is_absolute() or ".." in entry.parts or chr(92) in member.filename:
                    raise ValueError(f"Unsafe path in DAE archive: {entry}")
                target = temporary / entry
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target.open("xb") as sink:
                    shutil.copyfileobj(source, sink, length=1024 * 1024)
        ColabData(temporary, config)
        temporary.replace(destination)
    return ColabData(destination, config)


class ColabData:
    def __init__(self, directory, config):
        self.directory = Path(directory)
        self.manifest = read_json(self.directory / "manifest.json")
        if (self.manifest["schema"] != 1 or self.manifest["dataset"] != "GSE40279"
                or self.manifest["fold_design"] != fold_definition(config["cv"])
                or set(self.manifest["partitions"]) != set(PARTITIONS)):
            raise ValueError("DAE export has an incompatible dataset or CV design")
        source_files = self.manifest["files"]
        actual = {p.relative_to(self.directory).as_posix(): p
                  for p in self.directory.rglob("*") if p.is_file() and p.name != "manifest.json"}
        if set(actual) != set(source_files):
            raise ValueError("DAE package file inventory differs from its manifest")
        for name, path in actual.items():
            if file_record(path) != source_files[name]:
                raise ValueError(f"DAE package file failed verification: {name}")

        self.cpg_ids = read_ids(self.directory / "top75k_cpg_ids.txt")
        self.extra_ids = read_ids(self.directory / "cv_extra_cpg_ids.txt")
        self.sizes = self.manifest["feature_sizes"]
        if (len(self.cpg_ids) != self.sizes["top75k"] or not 0 < self.sizes["top10k"] < len(self.cpg_ids)
                or len(self.extra_ids) != self.manifest["cv_extra_training_columns"]
                or len(set(self.cpg_ids + self.extra_ids)) != len(self.cpg_ids + self.extra_ids)):
            raise ValueError("CpG identities are not unique nested contexts")
        self.ids, self.metadata, self.values = {}, {}, {}
        for part in PARTITIONS:
            self.ids[part] = read_ids(self.directory / f"{part}_sample_ids.txt")
            self.metadata[part] = pd.read_csv(self.directory / f"{part}_metadata.csv", keep_default_na=False,
                                              dtype={"sample_id": str, "subject_id": str})
            info = self.metadata[part]
            if (tuple(info["sample_id"]) != self.ids[part] or info["subject_id"].duplicated().any()
                    or info["sample_id"].duplicated().any() or not (info["split"] == part).all()
                    or not np.isfinite(info["age"]).all()
                    or len(info) != self.manifest["partitions"][part]):
                raise ValueError(f"{part} subject metadata mismatch")
            self.values[part] = self._matrix(f"{part}.npy", (len(info), len(self.cpg_ids)))
        if (set(self.ids["train"]).intersection(self.ids["validation"])
                or set(self.metadata["train"]["subject_id"]).intersection(self.metadata["validation"]["subject_id"])):
            raise ValueError("DAE train and validation subjects overlap")
        self.extra = self._matrix("cv_extra_train.npy", (len(self.ids["train"]), len(self.extra_ids)))
        self.folds = read_json(self.directory / "folds.json")["folds"]
        self.fold_columns = np.load(self.directory / "cv_context_columns.npy", allow_pickle=False)
        count = config["cv"]["folds"]
        if (self.fold_columns.shape != (count, len(self.cpg_ids)) or len(self.folds) != count
                or self.fold_columns.min() < 0
                or self.fold_columns.max() >= len(self.cpg_ids) + len(self.extra_ids)
                or any(len(set(row)) != len(row) for row in self.fold_columns)):
            raise ValueError("CV feature columns are invalid")
        expected, _ = split_folds(self.metadata["train"], count, config["cv"]["fold_seed"] + count,
                                  config["cv"]["age_quantiles"])
        for i, ((fit, held), saved) in enumerate(zip(expected, self.folds, strict=True), 1):
            if (saved["fit"], saved["held"], saved["seed"]) != (
                fit.tolist(), held.tolist(), config["cv"]["mask_seed"] + count * 100 + i
            ):
                raise ValueError(f"Fold {i} has different subjects or mask seed")
        self._masks = {}
        for rate in self.manifest["masks"]["rates"]:
            for seed in self.manifest["masks"]["seeds"]:
                self._masks[rate, seed] = self._load_mask(rate, seed)

    def _matrix(self, filename, shape):
        values = np.load(self.directory / filename, mmap_mode="r", allow_pickle=False)
        if values.shape != shape or values.dtype != np.float32:
            raise ValueError(f"Invalid beta matrix shape or dtype: {filename}")
        observed = values[~np.isnan(values)]
        if not np.isfinite(observed).all() or (observed < 0).any() or (observed > 1).any():
            raise ValueError(f"Invalid beta values in {filename}")
        return values

    def _load_mask(self, rate, seed):
        base = self.directory / "masks" / mask_name("target10k", rate, seed)
        meta = read_json(Path(str(base) + ".json"))
        packed = np.load(Path(str(base) + ".npy"), allow_pickle=False)
        shape = (len(self.ids["validation"]), self.sizes["top10k"])
        total = shape[0] * shape[1]
        if (tuple(meta["shape"]) != shape or packed.dtype != np.uint8 or packed.shape != ((total + 7) // 8,)
                or (meta["split"], meta["target_panel"], meta["missingness"], meta["seed"]) != (
                    "validation", "target10k", rate, seed)):
            raise ValueError(f"Invalid frozen mask: {base}")
        hidden = np.unpackbits(packed, count=total, bitorder="little").reshape(shape).view(bool)
        observed = np.isfinite(self.values["validation"][:, :shape[1]])
        count = int(observed.sum())
        if ((hidden & ~observed).any() or hidden.sum() != meta["masked_count"]
                or hidden.sum() != hidden_count(count, rate)):
            raise ValueError(f"Frozen mask hides unobserved cells or has the wrong size: {base}")
        return hidden

    def validation_case(self, values, rate, seed):
        targets = self.sizes["top10k"]
        return MaskCase.create(self.ids["validation"], self.cpg_ids[:targets], values[:, :targets],
                               seed, rate, self._masks[rate, seed])

    def cv_values(self, fold, context, rows):
        columns = self.fold_columns[fold - 1, :self.sizes[context]]
        rows = np.asarray(rows, dtype=np.intp)
        values = np.empty((len(rows), len(columns)), dtype=np.float32)
        ordinary = columns < len(self.cpg_ids)
        values[:, ordinary] = self.values["train"][np.ix_(rows, columns[ordinary])]
        values[:, ~ordinary] = self.extra[np.ix_(rows, columns[~ordinary] - len(self.cpg_ids))]
        ids = self.cpg_ids + self.extra_ids
        return values, tuple(ids[i] for i in columns)
