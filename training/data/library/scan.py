"""Hash archive members in physical order without extracting any untrusted path."""

import hashlib
import io
import json
from zipfile import ZipFile

from PIL import Image

from training import file_sha256

from . import ARCHIVES


def scan(root, cache, key):
    path = root / "originals" / ARCHIVES[key]
    cache.mkdir(exist_ok=True, parents=True)
    dest = cache / (key + ".jsonl")
    stamp = path.stat()
    digest = file_sha256(path)
    with ZipFile(path) as archive, dest.with_suffix(".part").open("w", encoding="utf-8") as out:
        if len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError(f"Ambiguous archive member in {key}")
        for item in sorted(archive.infolist(), key=lambda x: x.header_offset):
            if item.file_size > 64 * 1024**2 or item.flag_bits & 1:
                raise ValueError("Unsupported large or encrypted member")
            data = archive.read(item)
            if not item.filename.lower().endswith(".jpg"):
                continue
            try:
                with Image.open(io.BytesIO(data)) as photo:
                    w, h = photo.size
            except (ValueError, OSError):
                w, h = 0, 0
            row = [item.filename, hashlib.sha256(data).hexdigest(), w, h]
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    if stamp.st_mtime_ns != path.stat().st_mtime_ns or stamp.st_size != path.stat().st_size:
        raise ValueError("Archive changed during indexing")
    dest.with_suffix(".part").replace(dest)
    info = dict(archive=path.name, bytes=stamp.st_size, sha256=digest, index_sha256=file_sha256(dest))
    dest.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    print(key, "CRC and SHA-256 complete", flush=True)
