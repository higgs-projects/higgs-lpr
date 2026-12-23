"""Shared study manifest I/O, independent of any model backend."""

import json
from pathlib import Path

from training import file_sha256


def read(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")
    temp.replace(path)


def verify(path, digest):
    if file_sha256(Path(path)) != digest:
        raise ValueError(f"Experiment input changed: {path}")


def pin(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Study inputs changed: {path}")
    else:
        write_json(path, value)
