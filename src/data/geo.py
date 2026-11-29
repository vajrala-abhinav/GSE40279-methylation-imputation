"""Acquire original GEO files and resolve sample columns from explicit metadata."""

import csv
import gzip
import math
import re
import shutil
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

import pandas as pd

from .storage import file_record, read_json, temporary_target, write_json

GEO_HOST = "ftp.ncbi.nlm.nih.gov"
GSM = re.compile(r"GSM[0-9]+")
AGE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(?:years?\s+old|years?|yrs?|y)?", re.I)
LABELED_FIELD = re.compile(r"(?P<key>[^:]+):\s*(?P<value>.*)")
MISSING = {"", "na", "n/a", "nan", "null", "unknown", "not available", "not applicable"}


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.hrefs.extend(value for key, value in attrs if key == "href" and value)


def open_geo(url):
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname != GEO_HOST:
        raise ValueError(f"Expected an HTTPS GEO FTP URL, got {url}")
    try:
        return urllib.request.urlopen(url, timeout=90)
    except OSError as exc:
        raise RuntimeError(f"Could not download {url}: {exc}") from exc


def find_beta_url(index_url):
    with open_geo(index_url) as response:
        parser = Links()
        parser.feed(response.read().decode("utf-8"))
    candidates = set()
    for href in parser.hrefs:
        url = urljoin(index_url, href)
        parsed = urlsplit(url)
        if (parsed.scheme != "https" or parsed.hostname != GEO_HOST
                or not parsed.path.startswith(urlsplit(index_url).path)):
            continue
        name = Path(unquote(parsed.path)).name.lower()
        if re.search(r"[_-]gsm[0-9]+", name):
            continue  # The GEO sample-range supplements duplicate slices of the full matrix.
        if re.search(r"(?:avg|average)[._ -]*beta", name) and name.endswith(
            (".txt.gz", ".tsv.gz", ".csv.gz", ".txt", ".tsv", ".csv")
        ):
            candidates.add(url)
    if len(candidates) != 1:
        raise ValueError(
            f"Expected one processed average-beta file in {index_url}; found "
            f"{sorted(candidates)}. Set sources.beta_url to the verified GEO supplement URL."
        )
    return candidates.pop()


def download(root, label, url):
    name = Path(unquote(urlsplit(url).path)).name
    if not name or name in {".", ".."} or "/" in name or "\\" in name:
        raise ValueError(f"Unexpected GEO filename in {url}")
    path = root / "raw" / name
    audit = root / "raw" / f"{label}.json"
    if path.exists():
        if not audit.exists():
            raise ValueError(
                f"{path} has no download provenance. Supply it explicitly as a local original or move it aside."
            )
        record = read_json(audit)
        if record.get("url") == url and all(record.get(k) == v for k, v in file_record(path).items()):
            return path, record
        raise ValueError(f"Existing original {path} differs from its recorded source or checksum; move it aside to refresh.")

    with temporary_target(path) as pending:
        print(f"Downloading {url}", flush=True)
        with open_geo(url) as response, pending.open("wb") as out:
            if response.status != 200:
                raise ValueError(f"Expected HTTP 200 for complete GEO download, got {response.status} for {url}")
            size = response.headers.get("Content-Length")
            shutil.copyfileobj(response, out, length=1024 * 1024)
        if not pending.stat().st_size or (size is not None and pending.stat().st_size != int(size)):
            raise ValueError(f"Incomplete download of {url}")
        if name.lower().endswith(".gz"):
            with pending.open("rb") as stream:
                if stream.read(2) != b"\x1f\x8b":
                    raise ValueError(f"Expected a gzip GEO file at {url}")
        record = {"url": url, "path": path.relative_to(root).as_posix(), **file_record(pending)}
        # An interruption before finalizing the original leaves no source file to reuse.
        write_json(audit, record)
    return path, record


def acquire(root, sources, local_files=None):
    if local_files is not None:
        paths = [Path(path).resolve() for path in local_files]
        if len(set(paths)) != 2 or paths[0].name == paths[1].name:
            raise ValueError("Provide two distinct local source filenames")
        originals = []
        records = {}
        for label, path in zip(("beta", "metadata"), paths, strict=True):
            original = root / "raw" / path.name
            source_record = file_record(path)
            if original.exists() and source_record != file_record(original):
                raise ValueError(f"Existing original differs: {original}")
            if not original.exists():
                with temporary_target(original) as pending:
                    shutil.copyfile(path, pending)
            records[label] = {
                "url": sources.get(f"{label}_url"), "acquisition": "local_copy",
                "path": original.relative_to(root).as_posix(), **source_record,
            }
            originals.append(original)
        return (*originals, records)

    beta_url = sources.get("beta_url")
    discovery = root / "raw" / "beta-discovery.json"
    index = sources["supplement_index"]
    if beta_url is None:
        saved = read_json(discovery) if discovery.exists() else {}
        beta_url = saved.get("url") if saved.get("index") == index else None
        if beta_url is None:
            beta_url = find_beta_url(index)
            write_json(discovery, {"index": index, "url": beta_url})
    beta, beta_record = download(root, "beta", beta_url)
    metadata, metadata_record = download(root, "metadata", sources["metadata_url"])
    return beta, metadata, {"beta": beta_record, "metadata": metadata_record}


def open_text(path):
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    return opener(path, "rt", encoding="utf-8-sig", newline="")


def value_key(value):
    return re.sub(r"[_\s-]+", " ", value.strip().casefold())


def read_metadata(path, accession):
    fields = {}
    with open_text(path) as stream:
        for row in csv.reader(stream, delimiter="\t"):
            if not row:
                continue
            key = row[0].strip()
            if key.casefold() == "!series_matrix_table_begin":
                # Consume the embedded table only to verify the gzip trailer.
                while stream.read(1024 * 1024):
                    pass
                break
            if key in {"!Series_geo_accession", "!Sample_geo_accession", "!Sample_title",
                       "!Sample_source_name_ch1", "!Sample_description"} or key.startswith(
                           "!Sample_characteristics_ch1"
                       ):
                fields.setdefault(key, []).append([value.strip() for value in row[1:]])
    if fields.get("!Series_geo_accession") != [[accession]]:
        raise ValueError(f"{path.name} does not identify series {accession}")
    accessions = fields.get("!Sample_geo_accession", [])
    if len(accessions) != 1 or not accessions[0] or any(not GSM.fullmatch(x) for x in accessions[0]):
        raise ValueError("Series matrix lacks one valid !Sample_geo_accession row")
    sample_ids = accessions[0]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Duplicate GEO sample accession in metadata")
    for key, rows in fields.items():
        if key.startswith("!Sample_") and any(len(row) != len(sample_ids) for row in rows):
            raise ValueError(f"Metadata row {key} does not align with GEO accessions")

    records = []
    aliases = {}
    for index, sample_id in enumerate(sample_ids):
        characteristics = {}
        identifiers = {sample_id}
        for key, rows in fields.items():
            if not key.startswith("!Sample_") or key == "!Sample_geo_accession":
                continue
            for row in rows:
                value = row[index]
                if key in {"!Sample_title", "!Sample_source_name_ch1", "!Sample_description"} and value:
                    identifiers.add(value)
                match = LABELED_FIELD.fullmatch(value)
                if match:
                    name = value_key(match["key"])
                    characteristics.setdefault(name, []).append(match["value"].strip())
        ages = set()
        sexes = set()
        subjects = set()
        for name, values in characteristics.items():
            for value in values:
                if value.casefold() in MISSING:
                    continue
                if name in {"age", "age years", "age (years)", "age (year)", "age (y)", "age (yr)",
                            "age (yrs)", "chronological age", "age at blood draw"}:
                    match = AGE.fullmatch(value)
                    if not match or not 0 <= float(match[1]) <= 130 or not math.isfinite(float(match[1])):
                        raise ValueError(f"Invalid chronological age for {sample_id}: {value!r}")
                    ages.add(float(match[1]))
                if name in {"sex", "gender", "biological sex"}:
                    sex = {"m": "male", "male": "male", "f": "female", "female": "female",
                           "other": "other", "intersex": "intersex"}.get(value.casefold())
                    if sex is None:
                        raise ValueError(f"Unrecognized sex metadata for {sample_id}: {value!r}")
                    sexes.add(sex)
                if name in {"subject id", "subject identifier", "participant id", "donor id",
                            "individual id", "patient id", "subject", "participant", "donor"}:
                    subjects.add(value)
                    identifiers.add(value)
                if name in {"sample id", "sample identifier", "sample name", "sample",
                            "sentrix id", "sentrix position", "array id"}:
                    identifiers.add(value)
        if len(ages) != 1 or len(sexes) > 1 or len(subjects) > 1:
            raise ValueError(f"Missing or conflicting age, sex or subject metadata for {sample_id}")
        subject_id = next(iter(subjects), None)
        records.append({"sample_id": sample_id, "subject_id": subject_id,
                        "age": ages.pop(), "sex": next(iter(sexes), "unknown")})
        for alias in identifiers:
            aliases.setdefault(alias, set()).add(sample_id)

    metadata = pd.DataFrame(records)
    if metadata["subject_id"].notna().any():
        if metadata["subject_id"].isna().any() or metadata["subject_id"].duplicated().any():
            raise ValueError("Subject identifiers are partially missing or repeated; cannot create a subject-level split")
        subject_identity = "explicit GEO subject identifiers"
    else:
        metadata["subject_id"] = metadata["sample_id"]
        subject_identity = "GEO sample accession used as subject key; no explicit donor identifier"
    return metadata, aliases, subject_identity


def align_columns(headers, metadata, aliases):
    accessions = set(metadata["sample_id"])
    resolved = []
    for header in headers:
        candidates = {header} if header in accessions else aliases.get(header, set())
        if len(candidates) != 1:
            raise ValueError(
                f"Cannot uniquely map matrix column {header!r} to a GEO accession "
                f"(candidates: {sorted(candidates)})"
            )
        resolved.append(next(iter(candidates)))
    if len(resolved) != len(set(resolved)):
        raise ValueError("Multiple matrix columns map to the same GEO sample")
    missing = sorted(accessions.difference(resolved))
    if missing:
        raise ValueError(f"Matrix lacks {len(missing)} GEO metadata samples: {missing[:8]}")
    aligned = metadata.set_index("sample_id").loc[resolved].reset_index()
    aligned["matrix_column"] = headers
    return aligned
