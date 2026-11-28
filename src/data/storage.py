"""Portable paths, atomic file replacement, and artifact integrity."""

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
DIRECTORIES = (
    "raw", "processed", "metadata", "features", "masks", "controls",
    "model_outputs", "qc",
)


def data_root(default="../GSE40279-data", override=None):
    path = Path(override if override is not None else os.environ.get("METHYLATION_DATA_ROOT", default)).expanduser()
    root = (PROJECT / path).resolve() if not path.is_absolute() else path.resolve()
    if root == PROJECT or PROJECT in root.parents or root in PROJECT.parents:
        raise ValueError(f"Data root must be a separate directory outside this checkout: {root}")
    return root


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_record(path):
    return {"bytes": path.stat().st_size, "sha256": digest(path)}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def temporary_target(path):
    """Write a complete sibling file before replacing its destination."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".partial-", suffix=path.suffix,
                                     delete=False) as stream:
        pending = Path(stream.name)
    try:
        yield pending
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def write_json(path, data):
    with temporary_target(path) as pending:
        pending.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n",
                           encoding="utf-8")


@contextmanager
def pipeline_lock(path):
    """Release an OS lock even when a build process is interrupted."""
    with path.open("a+b") as stream:
        stream.seek(0)
        if not stream.read(1):
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(f"Another dataset build holds {path}") from exc
        else:
            import fcntl

            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another dataset build holds {path}") from exc
        yield
