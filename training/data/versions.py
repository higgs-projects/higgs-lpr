"""Freeze custom manifests per run, with verified references to the original image bytes."""

import hashlib
import json
from pathlib import Path

from training import file_sha256
from training.artifacts import read, verify, write_json

from . import custom
from .manifest import SPLITS, write_line


def identity(folder):
    files = {p.relative_to(folder).as_posix(): file_sha256(p) for p in custom.manifests(folder)}
    return dict(files=files, sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest())


def freeze(root, run, previous=None):
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"Missing custom directory: {root}")
    target = run.resolve() / "dataset/custom"
    target.mkdir(parents=True)
    source = root
    expected = None
    if previous:
        previous = Path(previous).resolve()
        meta = read(previous / "run.json")
        if "custom_version" in meta:
            source = previous / "dataset/custom"
            expected = read(previous / "dataset/version.json")
            if expected != identity(source) or expected["sha256"] != meta["custom_version"]:
                raise ValueError("Frozen custom version changed")
        else:
            # Pre-versioned runs list the exact manifests used. Ignore later additions.
            files = dict(meta["sampling"]["custom"]["inputs"])
            color = "color/val/labels.jsonl"
            if (root / color).is_file():
                files[color] = file_sha256(root / color)
            expected = dict(files=files)
    files = (expected or identity(root))["files"]
    for name, digest in files.items():
        path = source / name
        if (
            not path.is_relative_to(source)
            or path.resolve() != path
            or Path(name).is_absolute()
            or path.suffix != ".jsonl"
        ):
            raise ValueError("Invalid custom manifest path")
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(path.read_bytes())
        verify(dest, digest)
    if not previous:
        for split in SPLITS:
            loose = list(custom.loose(root, split))
            if not loose:
                continue
            folder = target / split
            folder.mkdir(exist_ok=True)
            with (folder / "labels.jsonl").open("w", encoding="utf8") as stream:
                for _, row in loose:
                    write_line(stream, row)
    version = identity(target)
    if expected and version["files"] != files:
        raise ValueError("Incomplete custom snapshot")
    write_json(target.parent / "version.json", version)
    return target
