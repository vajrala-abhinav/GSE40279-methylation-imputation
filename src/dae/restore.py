"""Recreate the frozen DAE export directly from GEO without a local master matrix."""

import csv
import gzip
import hashlib
import io
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from src.data.build_dataset import NATURAL_NA, read_ids
from src.data.geo import open_geo, read_metadata
from src.data.storage import PROJECT, data_root, file_record, pipeline_lock

from .data import ColabData, PARTITIONS

RECIPE = PROJECT / "config" / "dae-geo-recipe.zip"
MATRICES = {"train.npy", "validation.npy", "cv_extra_train.npy"}
METADATA = {f"{split}_metadata.csv" for split in PARTITIONS}


class HashedReader:
    def __init__(self, stream):
        self.stream = stream
        self.checksum = hashlib.sha256()
        self.bytes_read = 0

    def read(self, size=-1):
        block = self.stream.read(size)
        self.checksum.update(block)
        self.bytes_read += len(block)
        return block

    def verify(self, expected):
        if self.bytes_read != expected["bytes"] or self.checksum.hexdigest() != expected["sha256"]:
            raise ValueError("Downloaded GEO beta archive differs from the frozen source")


def _download_metadata(source, sample_ids, temporary, target):
    """Filter the GEO series header before interpreting any individual metadata."""
    with open_geo(source["url"]) as response:
        if response.status != 200:
            raise RuntimeError(f"Expected HTTP 200 for the GEO series header, got {response.status}")
        with gzip.GzipFile(fileobj=response) as compressed, io.TextIOWrapper(
            compressed, encoding="utf-8-sig", newline=""
        ) as text:
            rows = []
            for row in csv.reader(text, delimiter="\t"):
                if not row:
                    continue
                key = row[0].strip()
                if key.casefold() == "!series_matrix_table_begin":
                    break
                if key in {"!Series_geo_accession", "!Sample_geo_accession", "!Sample_source_name_ch1"} or key.startswith(
                    "!Sample_characteristics_ch1"
                ):
                    rows.append(row)

    accessions, = [row[1:] for row in rows if row[0] == "!Sample_geo_accession"]
    codes, = [row[1:] for row in rows if row[0] == "!Sample_source_name_ch1"]
    if len(codes) != len(accessions) or len(set(accessions)) != len(accessions):
        raise ValueError("The GEO accession and matrix header rows do not align")
    original_positions = {sample.strip(): i for i, sample in enumerate(accessions)}
    ordered_ids = sample_ids["train"] + sample_ids["validation"]
    selected = [original_positions[sample] for sample in ordered_ids]
    # Reuse the project's metadata parser once the cohort whitelist has been applied.
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        for row in rows:
            if row[0] == "!Series_geo_accession":
                writer.writerow(row)
            else:
                if len(row) - 1 != len(accessions):
                    raise ValueError(f"GEO metadata columns do not align: {row[0]}")
                writer.writerow([row[0], *(row[i + 1] for i in selected)])
    metadata, _, _ = read_metadata(temporary, "GSE40279")
    metadata = metadata.set_index("sample_id")
    for split, samples in sample_ids.items():
        subset = metadata.loc[list(samples)].reset_index().assign(split=split)
        subset[["sample_id", "subject_id", "age", "sex", "split"]].to_csv(
            target / f"{split}_metadata.csv", index=False, lineterminator="\n"
        )
    subset_codes = {sample: codes[index].strip() for sample, index in zip(ordered_ids, selected, strict=True)}
    if len(set(subset_codes.values())) != len(ordered_ids):
        raise ValueError("Frozen subjects do not have unique GEO matrix columns")
    return subset_codes


def _read_profiles(text, target, sample_ids, codes):
    columns = text.readline().rstrip("\r\n").split("\t")
    if columns[0] != "ID_REF" or len(columns) != len(set(columns)):
        raise ValueError("Unexpected or duplicate columns in the GEO beta header")
    coordinates = {key: index for index, key in enumerate(columns)}
    selected = {split: [coordinates[codes[sample]] for sample in samples] for split, samples in sample_ids.items()}
    if any(index == 0 for indices in selected.values() for index in indices):
        raise ValueError("A frozen sample mapped to the probe ID column")
    common = read_ids(target / "top75k_cpg_ids.txt")
    extras = read_ids(target / "cv_extra_cpg_ids.txt")
    wanted = {**{cpg: (False, index) for index, cpg in enumerate(common)},
              **{cpg: (True, index) for index, cpg in enumerate(extras)}}
    arrays = {
        key: np.lib.format.open_memmap(target / file_name, mode="w+", dtype=np.float32,
                                      shape=(len(sample_ids[split]), len(ids)), fortran_order=True)
        for key, file_name, split, ids in (
            ("train", "train.npy", "train", common),
            ("validation", "validation.npy", "validation", common),
            ("extra", "cv_extra_train.npy", "train", extras)
        )
    }
    seen = set()
    for line in text:
        cpg = line.partition("\t")[0]
        if cpg not in wanted:
            continue
        if cpg in seen:
            raise ValueError(f"Duplicate frozen probe in GEO: {cpg}")
        fields = line.rstrip("\r\n").split("\t")
        if len(fields) != len(columns):
            raise ValueError(f"GEO beta column count mismatch for {cpg}")
        seen.add(cpg)
        extra, position = wanted[cpg]
        layouts = (("extra", "train"),) if extra else (("train", "train"), ("validation", "validation"))
        for key, split in layouts:
            # Only parse beta values at whitelisted indices. The original compressed file is never stored.
            tokens = (fields[index].strip() for index in selected[split])
            values = np.fromiter((np.nan if token.casefold() in NATURAL_NA else float(token)
                                  for token in tokens), dtype=np.float64, count=len(selected[split]))
            arrays[key][:, position] = values
        if len(seen) % 20000 == 0:
            print(f"Restored {len(seen):,} of {len(wanted):,} frozen CpGs", flush=True)
    missing = set(wanted).difference(seen)
    if missing:
        raise ValueError(f"GEO is missing {len(missing):,} frozen CpGs")
    for matrix in arrays.values():
        matrix.flush()


def _read_recipe(path, target):
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        expected = (set(manifest["files"]) - MATRICES - METADATA) | {"manifest.json"}
        if set(archive.namelist()) != expected or len(archive.namelist()) != len(expected):
            raise ValueError("The DAE recipe has unexpected or repeated files")
        for name in sorted(expected):
            key = Path(name)
            if key.is_absolute() or key.drive or ".." in key.parts or chr(92) in name:
                raise ValueError(f"Unsafe DAE recipe path: {name}")
            output = target / key
            output.parent.mkdir(exist_ok=True, parents=True)
            with archive.open(name) as source, output.open("xb") as stream:
                shutil.copyfileobj(source, stream)
            if name != "manifest.json" and file_record(output) != manifest["files"][name]:
                raise ValueError(f"Invalid recipe artifact: {name}")
    return manifest


def restore_from_geo(destination, config, recipe=RECIPE):
    destination = data_root(override=destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with pipeline_lock(destination.parent / f".{destination.name}.lock"):
        if destination.exists():
            ColabData(destination, config)
            with ZipFile(recipe) as archive:
                if archive.read("manifest.json") != (destination / "manifest.json").read_bytes():
                    raise ValueError(f"A different export already exists at {destination}")
            return destination
        with TemporaryDirectory(prefix=".dae-geo-", dir=destination.parent) as folder:
            work = Path(folder)
            target = work / "export"
            target.mkdir()
            manifest = _read_recipe(recipe, target)
            samples = {split: read_ids(target / f"{split}_sample_ids.txt") for split in PARTITIONS}
            if (set(samples["train"]).intersection(samples["validation"])
                    or any(len(set(ids)) != manifest["partitions"][split] or len(ids) != len(set(ids))
                           for split, ids in samples.items())):
                raise ValueError("The frozen train and validation identifiers are invalid")
            print("Reading the official GEO series header", flush=True)
            codes = _download_metadata(manifest["source_files"]["metadata"], samples, work / "metadata.tsv", target)
            for name in METADATA:
                if file_record(target / name) != manifest["files"][name]:
                    raise ValueError(f"Rebuilt metadata is not identical to the frozen export: {name}")
            beta = manifest["source_files"]["beta"]
            print(f"Streaming {beta['bytes'] / 10**9:.2f} GB from GEO to rebuild the train/validation export", flush=True)
            with open_geo(beta["url"]) as response:
                if response.status != 200:
                    raise RuntimeError(f"Expected HTTP 200 for the GEO beta stream, got {response.status}")
                verified = HashedReader(response)
                with gzip.GzipFile(fileobj=verified) as compressed, io.TextIOWrapper(
                    compressed, encoding="utf-8-sig", newline=""
                ) as text:
                    _read_profiles(text, target, samples, codes)
                verified.verify(beta)
            ColabData(target, config)
            target.replace(destination)
    return destination
