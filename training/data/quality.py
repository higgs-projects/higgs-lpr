"""Stream optional blind grades beside the pinned public test records, never training data."""

import argparse
import json
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

from training.artifacts import read, verify
from training.data.library import official_index
from training.data.paths import settings

SOURCES = ("crpd", "ccpd2020", "ccpd2019")
SCHEMA = "lpr/quality/v1"


def unreadable(reading):
    """A partial transcription still counts as having read at least one character."""
    return not reading.strip("?")


def quality_index(root, source, spec, *, folder=None):
    """Older libraries have no grades. A broken or mismatched release must never silently join."""
    folder = folder or root / "quality"
    if source not in SOURCES or not folder.exists():
        return None
    version = read(folder / "version.json")
    if version["schema"] != SCHEMA or set(version["sources"]) != set(SOURCES):
        raise ValueError("Invalid quality release")
    info = version["sources"][source]
    if (
        info["index_sha256"] != spec["index_sha256"]
        or info["split"] != spec.get("origin_split", spec.get("split"))
        or info["split"] != "test"
        or ("plates" in spec and info["plates"] != spec["plates"])
    ):
        raise ValueError(f"Quality release does not match {source} test protocol")
    path = folder / f"{source}.jsonl"
    verify(path, info["sha256"])
    return path, dict(version=version["version"], sha256=info["sha256"], source_plates=info["plates"])


def tagged_rows(index, split, quality=None):
    """Join in source order, before workers run. Invalid targets still occupy their own slot."""
    stream = quality[0].open(encoding="utf-8") if quality else nullcontext()
    with index.open(encoding="utf-8") as rows, stream as grades:
        for line, row in enumerate(map(json.loads, rows), 1):
            if row["origin_split"] != split:
                continue
            tags = []
            if grades is not None:
                for j in range(len(row["plates"])):
                    item = json.loads(next(grades, "null"))
                    if not item or (
                        item["source"],
                        item["line"],
                        item["plate_index"],
                        item["sha256"],
                        item["subset"],
                    ) != (row["source"], line, j, row["sha256"], row["subset"]):
                        raise ValueError(f"Quality identity mismatch at {index}:{line}/{j}")
                    grade, blank = item["grade"], item["unreadable"]
                    if grade not in ("A", "B", "C", "D") or blank is not unreadable(item["blind_read"]):
                        raise ValueError(f"Invalid grade at {index}:{line}/{j}")
                    tags.append((grade, blank))
            yield row, tags
        if grades is not None and next(grades, None) is not None:
            raise ValueError(f"Extra quality records for {index}")


def check(root, folder=None):
    folder = folder or root / "quality"
    release = read(root / "metadata/release.json")
    version = read(folder / "version.json")
    for source in SOURCES:
        spec = read(root / "benchmarks" / f"{source}.json")
        if spec != release["benchmarks"][source]:
            raise ValueError(f"Changed protocol: {source}")
        index = official_index(root, source)
        verify(index, spec["index_sha256"])
        quality = quality_index(root, source, spec, folder=folder)
        counts = Counter()
        blank = 0
        for _, tags in tagged_rows(index, spec["origin_split"], quality):
            for grade, is_blank in tags:
                counts[grade] += 1
                blank += is_blank
        info = version["sources"][source]
        if counts.total() != spec["plates"] or dict(counts) != info["grades"] or blank != info["unreadable"]:
            raise ValueError(f"Quality totals differ: {source}")
        print(source, counts.total(), dict(counts), "unreadable", blank)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=settings().root)
    check(parser.parse_args().root.expanduser())
