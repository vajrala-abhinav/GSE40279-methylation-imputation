"""Stream the official CpG-by-sample table into a sample-by-CpG memory map."""

import csv
import re

import numpy as np

from .geo import align_columns, open_text, read_metadata
from .storage import temporary_target

CPG = re.compile(r"cg[0-9]+(?:_[A-Za-z0-9]+)?", re.I)
# Some processed arrays also publish non-CpG probe identifiers. Keep them in the master.
OTHER_PROBE = re.compile(r"(?:ch\.[A-Za-z0-9.]+|rs[0-9]+)", re.I)
ID_HEADERS = {"", "id", "id_ref", "probe", "probe_id", "probeid", "cpg", "cpg_id", "ilmnid"}
NATURAL_NA = {"", "na", "n/a", "nan", "null"}
BLOCK = 1024


def inspect_matrix(path):
    with open_text(path) as stream:
        first = stream.readline()
        if not first:
            raise ValueError(f"Empty beta matrix: {path}")
        delimiter = "\t" if "\t" in first else ","
        header = next(csv.reader([first], delimiter=delimiter, strict=True))
        if len(header) < 2:
            raise ValueError(f"Expected a tab- or comma-separated beta header in {path}")
        preview = None
        count = 0
        for line in stream:
            if not line.isspace():
                if preview is None:
                    preview = next(csv.reader([line], delimiter=delimiter, strict=True))
                count += 1
    if preview is None:
        raise ValueError(f"No probes in {path}")
    first_label = header[0].strip().casefold().replace(" ", "_")
    if len(header) == len(preview) and first_label in ID_HEADERS:
        sample_headers = header[1:]
        id_header = header[0]
    elif len(header) + 1 == len(preview):
        sample_headers = header
        id_header = None
    else:
        raise ValueError(
            f"Unexpected header in {path}: first label {header[0]!r}, "
            f"{len(header)} header fields, {len(preview)} fields in first probe row"
        )
    if not (CPG.fullmatch(preview[0].strip()) or OTHER_PROBE.fullmatch(preview[0].strip())):
        raise ValueError(f"Expected a probe ID in the first data column, got {preview[0]!r}")
    inspection = {"delimiter": "tab" if delimiter == "\t" else "comma",
                  "id_header": id_header, "sample_columns": len(sample_headers),
                  "first_probe_id": preview[0].strip(), "data_rows": count}
    return [s.strip() for s in sample_headers], count, delimiter, inspection


def build_master(root, beta_path, metadata_path, accession, invalid_policy):
    if invalid_policy not in {"error", "as_missing"}:
        raise ValueError("matrix.invalid_beta must be error or as_missing")
    headers, probe_count, delimiter, inspection = inspect_matrix(beta_path)
    print(f"Inspected {beta_path.name}: {inspection}", flush=True)
    metadata, aliases, subject_identity = read_metadata(metadata_path, accession)
    aligned = align_columns(headers, metadata, aliases)
    probes = []
    seen = set()
    natural_missing = 0
    invalid_count = 0
    width = len(aligned)
    block = np.empty((BLOCK, width), dtype=np.float64)

    with temporary_target(root / "processed" / "methylation.npy") as pending:
        matrix = np.lib.format.open_memmap(
            pending, mode="w+", dtype=np.float32, shape=(width, probe_count), fortran_order=True
        )
        try:
            with open_text(beta_path) as source:
                rows = csv.reader(source, delimiter=delimiter, strict=True)
                next(rows)
                for row in rows:
                    if not row or (len(row) == 1 and not row[0].strip()):
                        continue
                    index = len(probes)
                    if len(row) != width + 1 or index >= probe_count:
                        raise ValueError(f"Unexpected beta field count or extra probe at line {rows.line_num}")
                    probe = row[0].strip()
                    if not (CPG.fullmatch(probe) or OTHER_PROBE.fullmatch(probe)):
                        raise ValueError(f"Invalid probe identifier {probe!r} at line {rows.line_num}")
                    if probe.casefold() in seen:
                        raise ValueError(f"Duplicate probe identifier {probe!r} at line {rows.line_num}")
                    seen.add(probe.casefold())
                    probes.append(probe)
                    try:
                        block[index % BLOCK] = [
                            np.nan if item.strip().casefold() in NATURAL_NA else float(item)
                            for item in row[1:]
                        ]
                    except ValueError as exc:
                        raise ValueError(f"Non-numeric beta field for probe {probe!r}") from exc
                    if (index + 1) % BLOCK == 0 or index + 1 == probe_count:
                        start = index // BLOCK * BLOCK
                        slab = block[:index - start + 1]
                        natural_missing += int(np.isnan(slab).sum())
                        invalid = (~np.isnan(slab)) & ((slab < 0) | (slab > 1) | ~np.isfinite(slab))
                        if invalid_policy == "error" and invalid.any():
                            position, sample = np.argwhere(invalid)[0]
                            raise ValueError(
                                f"Invalid beta {slab[position, sample]} for {probes[start + position]} "
                                f"and {aligned.iloc[sample]['sample_id']}; expected [0, 1]"
                            )
                        invalid_count += int(invalid.sum())
                        slab[invalid] = np.nan
                        matrix[:, start:index + 1] = slab.T
            if len(probes) != probe_count:
                raise ValueError(f"Parsed {len(probes)} probe rows; inspection counted {probe_count}")
            matrix.flush()
        finally:
            del matrix  # Close the Windows mapping before replacing the target.

    with temporary_target(root / "processed" / "probe_ids.txt") as pending:
        pending.write_text("\n".join(probes) + "\n", encoding="utf-8")
    with temporary_target(root / "processed" / "sample_ids.txt") as pending:
        pending.write_text("\n".join(aligned["sample_id"]) + "\n", encoding="utf-8")
    with temporary_target(root / "metadata" / "samples.csv") as pending:
        aligned.to_csv(pending, index=False)
    return {**inspection, "samples": width, "probes": probe_count, "subject_identity": subject_identity,
            "natural_missing_cells": natural_missing, "invalid_beta_cells": invalid_count,
            "invalid_beta_policy": invalid_policy, "dtype": "float32", "orientation": "samples by probes"}


def read_ids(path):
    return tuple(path.read_text(encoding="utf-8").splitlines())
