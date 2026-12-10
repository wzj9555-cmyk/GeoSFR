"""Experiment metadata and atomic publication of complete artifacts."""

import csv
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

import yaml


def load_config(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def file_record(path):
    stat = path.stat()
    return {"path": str(path.resolve()), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@contextmanager
def publish_directory(destination):
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}-") as temp:
        working = Path(temp) / "output"
        working.mkdir()
        yield working
        working.rename(destination)


@contextmanager
def publish_file(destination):
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}-") as temp:
        working = Path(temp) / destination.name
        yield working
        destination.hardlink_to(working)
