"""Build and validate the external dataset in restartable dependency stages."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from platform import python_version

import numpy as np
import yaml

from .build_dataset import build_master
from .controls import freeze_controls, permute_columns, verify_marginals
from .feature_ranking import FEATURE_SETS, freeze_features
from .geo import acquire
from .loaders import Dataset
from .masks import freeze_masks, mask_paths
from .splits import SPLITS, freeze_splits
from .storage import (DIRECTORIES, PROJECT, data_root, digest, file_record, pipeline_lock,
                      read_json, write_json)

MODULES = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT / "config" / "dataset.yaml"


def load_config(path=DEFAULT_CONFIG):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if config.get("schema_version") != 1 or config.get("accession") != "GSE40279":
        raise ValueError("Expected schema version 1 and accession GSE40279")
    return config


def stage_key(inputs, modules):
    provenance = {name: digest(MODULES / f"{name}.py") for name in (*modules, "storage")}
    identity = json.dumps({"inputs": inputs, "code": provenance}, sort_keys=True)
    return hashlib.sha256(identity.encode()).hexdigest()


def prepare(root, config, local_files=None):
    from .qc import make_reports, report_paths

    root = data_root(config["data_root"], root)
    root.mkdir(parents=True, exist_ok=True)
    with pipeline_lock(root / ".pipeline.lock"):
        for directory in (*DIRECTORIES, ".stages"):
            (root / directory).mkdir(exist_ok=True)
        return _prepare(root, config, local_files, make_reports, report_paths)


def _prepare(root, config, local_files, make_reports, report_paths):
    final_path = root / "dataset_manifest.json"
    beta, metadata, sources = acquire(root, config["sources"], local_files)
    packages = {pkg: version(pkg) for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "PyYAML", "pyarrow")}
    stages = {}

    def run(name, paths, inputs, modules, action):
        key = stage_key(inputs, modules)
        marker = root / ".stages" / f"{name}.json"
        stamp = read_json(marker) if marker.exists() else {}
        records = stamp.get("files", {})
        if (stamp.get("key") == key and set(records) == set(paths)
                and all((root / path).is_file() and file_record(root / path) == records[path]
                        for path in paths)):
            print(f"{name}: verified existing artifacts", flush=True)
        else:
            final_path.unlink(missing_ok=True)
            print(f"{name}: building", flush=True)
            result = action()
            records = {path: file_record(root / path) for path in paths}
            obsolete = set(stamp.get("files", {})) - set(paths)
            for path in obsolete:
                target = root / path
                if root in target.resolve().parents and target.is_file() and file_record(target) == stamp["files"][path]:
                    target.unlink()
            stamp = {"key": key, "files": records, "result": result}
            write_json(marker, stamp)
        stages[name] = stamp
        return stamp["result"]

    master = run("master", ["processed/methylation.npy", "processed/probe_ids.txt",
                            "processed/sample_ids.txt", "metadata/samples.csv"],
                 [sources, config["matrix"], config["accession"], packages["numpy"], packages["pandas"]],
                 ["geo", "build_dataset"],
                 lambda: build_master(root, beta, metadata, config["accession"], config["matrix"]["invalid_beta"]))
    splits = run("splits", ["metadata/splits.csv"],
                 [stages["master"]["files"]["metadata/samples.csv"], config["split"], packages["pandas"],
                  packages["scikit-learn"]], ["splits"], lambda: freeze_splits(root, config["split"]))
    features = run("features", ["qc/training_probe_qc.csv", "features/training_ranking.csv",
                                "features/definitions.json", *[f"features/{name}.txt" for name in FEATURE_SETS]],
                   [stages["master"]["files"], stages["splits"]["files"], config["qc"], config["features"],
                    packages["numpy"], packages["pandas"]], ["feature_ranking"],
                   lambda: freeze_features(root, config["qc"], config["features"]))
    dataset = Dataset(root, _building=True)
    inputs = [stages[name]["files"] for name in ("master", "splits", "features")]
    masks = run("masks", mask_paths(config["masks"]), [inputs, config["masks"], packages["numpy"]],
                ["masks", "loaders", "feature_ranking"], lambda: freeze_masks(dataset, config["masks"]))

    def prepare_controls():
        spec = freeze_controls(root, config["controls"])
        cpgs = dataset.load_feature_ids("top10k")[:256]
        for split in ("train", "validation"):
            original = dataset.load_columns(split, cpgs)
            shuffled = permute_columns(original, split, spec["seeds"][split])
            verify_marginals(original, shuffled)
            if np.array_equal(original.values, shuffled.values, equal_nan=True):
                raise ValueError(f"Negative control check did not move any observed values in {split}")
        return {**spec, "verified_cpg_count_per_split": len(cpgs)}

    controls = run("controls", ["controls/generator.json"], [inputs, config["controls"], packages["numpy"]],
                   ["controls", "loaders"], prepare_controls)
    has_sex = any(dataset.load_metadata(split)["sex"].ne("unknown").any() for split in SPLITS)

    figures = run("qc", report_paths(has_sex),
                  [inputs, stages["masks"]["files"], config["split"]["seed"], packages],
                  ["qc", "loaders"], lambda: make_reports(dataset, has_sex, masks, config["split"]["seed"]))
    artifacts = {path: record for stage in stages.values() for path, record in stage["files"].items()}
    manifest = {
        "schema_version": 1, "accession": config["accession"],
        "accession_url": config["sources"]["accession_url"],
        "provenance": "local_inputs" if local_files is not None else "geo_download",
        "sources": sources, "config": config, "software": {"python": python_version(), **packages}, "master": master,
        "splits": splits, "features": features, "masks": {"count": len(masks), "split": "validation"},
        "controls": controls, "qc": figures, "artifacts": artifacts,
        "raw_bytes": sum(source["bytes"] for source in sources.values()),
        "artifact_bytes": sum(record["bytes"] for record in artifacts.values()),
        "restrictions": ["no model training", "no final test masks or evaluation",
                         "no held-out methylation values used to fit or select features"],
    }
    if not final_path.exists() or read_json(final_path) != manifest:
        write_json(final_path, manifest)
    return manifest
