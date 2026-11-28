"""Generate a deterministic miniature GEO-style fixture for smoke tests."""

import csv
import gzip
from copy import deepcopy

import numpy as np


def create_fixture(directory, config):
    beta = directory / "synthetic_average_beta.txt.gz"
    metadata = directory / "synthetic_series_matrix.txt.gz"
    rng = np.random.default_rng(887)
    count = 80
    samples = [f"GSM{10000 + i}" for i in range(count)]
    cpgs = [f"cg{i:08d}" for i in range(64)]
    values = rng.uniform(0.04, 0.96, size=(count, len(cpgs))).round(8)
    values[0, 0] = np.nan
    values[::6, 1] = np.nan
    values[:, 2] = 0.50
    values[:, 3] = np.nan
    values[0, 4] = 0
    values[1, 4] = 1

    aliases = [f"Blood specimen {i + 1:02}" for i in range(count)]
    order = rng.permutation(count)
    with gzip.open(beta, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["ID_REF", *[aliases[i] for i in order]])
        for cpg, column in zip(cpgs, values.T, strict=True):
            writer.writerow([cpg, *["NA" if np.isnan(column[i]) else column[i] for i in order]])

    rows = [
        ["!Series_geo_accession", "GSE40279"],
        ["!Sample_title", *aliases],
        ["!Sample_geo_accession", *samples],
        ["!Sample_source_name_ch1", *["whole blood"] * count],
        ["!Sample_characteristics_ch1", *[f"age: {20 + 0.625 * i} years" for i in range(count)]],
        ["!Sample_characteristics_ch1", *[f"sex: {'F' if i % 2 else 'male'}" for i in range(count)]],
        ["!Sample_characteristics_ch1", *[f"donor ID: D{i:03}" for i in range(count)]],
        ["!series_matrix_table_begin"],
        ["ID_REF", *samples],
        ["!series_matrix_table_end"],
    ]
    write_metadata(metadata, rows)
    fixture_config = deepcopy(config)
    fixture_config["features"]["small_count"] = 8
    fixture_config["features"]["common_count"] = 16
    return fixture_config, beta, metadata, rows, samples, cpgs, values, order


def write_metadata(path, rows):
    with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", quoting=csv.QUOTE_ALL)
        writer.writerows(rows)
