"""Read scene bytes from an allow-listed archive without extracting paths from a ZIP."""

import hashlib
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

    def cache_path(self):
        if not self.digest or not re.fullmatch(r"[a-f0-9]{64}", self.digest):
            raise ValueError("Expected scene SHA-256")
        return self.originals.parent / "cache" / "scenes" / self.digest[:2] / (self.digest + ".jpg")

    def read_bytes(self):
        if self.digest and os.getenv("PLATE_SCENE_CACHE") == "1":
            path = self.cache_path()
            try:
                with path.open("rb") as stream:
                    if os.fstat(stream.fileno()).st_size > 64 * 1024**2:
                        raise ValueError(f"Unexpectedly large scene cache file: {path}")
                    raw = stream.read()
            except FileNotFoundError:
                pass
            else:
                if hashlib.sha256(raw).hexdigest() != self.digest:
                    raise ValueError(f"Corrupt scene cache: {path}")
                return raw
        with self.open("rb") as stream:
            return stream.read()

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
