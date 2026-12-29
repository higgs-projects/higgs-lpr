"""Verify legacy custom snapshots for historical runs."""

import hashlib
import json

from training import file_sha256

from . import custom


def identity(folder):
    files = {p.relative_to(folder).as_posix(): file_sha256(p) for p in custom.manifests(folder)}
    return dict(files=files, sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest())
