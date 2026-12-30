"""Prefer local source images. Fall back to an allow-listed archive only on absence."""

import hashlib
import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock
from zipfile import ZipFile

from . import ARCHIVES

GLPD_ARCHIVE = "GLPD_1000_31.zip"
_opening = Lock()


def archive(originals, key):
    with _opening:
        return _open(originals, key)


@lru_cache(maxsize=5)
def _open(originals, key):
    path = originals / (GLPD_ARCHIVE if key == "glpd" else ARCHIVES[key])
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"Missing or indirect original archive: {path}")
    return ZipFile(path)


@dataclass(frozen=True)
class ArchiveImage:
    originals: Path
    source: str
    name: str
    digest: str | None = None
    split: str | None = None

    def local_path(self):
        if self.source not in ARCHIVES or not self.digest or not re.fullmatch(r"[a-f0-9]{64}", self.digest):
            raise ValueError("Expected a public source and SHA-256")
        folder = self.originals.parent / "datasets" / self.source
        if self.source == "cblprd":
            if self.split not in ("train", "val"):
                raise ValueError("Expected a synthetic train or val image")
            folder = folder / "crops" / self.split
        return folder / "images" / self.digest[:2] / (self.digest + ".jpg")

    def read_bytes(self):
        if self.digest:
            path = self.local_path()
            try:
                with path.open("rb") as stream:
                    if os.fstat(stream.fileno()).st_size > 64 * 1024**2:
                        raise ValueError(f"Oversized image: {path}")
                    raw = stream.read()
            except FileNotFoundError:
                with self.open("rb") as stream:
                    raw = stream.read()
            if hashlib.sha256(raw).hexdigest() != self.digest:
                raise ValueError(f"Image digest mismatch: {self.source}/{self.name}")
            return raw
        with self.open("rb") as stream:
            return stream.read()

    @classmethod
    def from_index(cls, root, row):
        return cls(root / "originals", row["source"], row["member"], row["sha256"], row["origin_split"])

    def open(self, mode="rb"):
        if mode != "rb":
            raise ValueError("Archive images are read-only")
        z = archive(self.originals, self.source)
        member = z.getinfo(self.name)
        if member.file_size > 64 * 1024**2:
            raise ValueError("Unexpectedly large archive member")
        return z.open(member)

    @classmethod
    def from_manifest(cls, folder, row):
        # Only the mixed detection profile can resolve sibling archives.
        if folder.parent.name != "detection" or folder.parent.parent.name != "manifests":
            raise ValueError("Expected manifests/detection/<split> under the library root")
        member = Path(row["image"])
        if (
            row["kind"] != "scene"
            or row["source"] not in ("ccpd2019", "ccpd2020", "crpd")
            or member.is_absolute()
            or ".." in member.parts
            or member.suffix.lower() != ".jpg"
        ):
            raise ValueError("Invalid archive-backed scene")
        return cls(folder.parents[2] / "originals", row["source"], row["image"], row.get("sha256"))


@lru_cache(maxsize=1)
def _crop_members(index, mtime_ns):
    """Build this reverse lookup only when an extracted crop is absent."""
    with index.open(encoding="utf-8") as stream:
        return {(r["origin_split"], r["sha256"]): r["member"] for r in map(json.loads, stream)}


def crop_input(root, path, split, digest):
    if not digest or path.exists() or root.parts[-3:] != ("datasets", "cblprd", "crops"):
        return path
    index = root.parent / "index.jsonl"
    member = _crop_members(index, index.stat().st_mtime_ns)[split, digest]
    ref = ArchiveImage(root.parents[2] / "originals", "cblprd", member, digest, split)
    if ref.local_path() != path:
        raise ValueError("Unexpected CBLPRD crop path")
    return ref
