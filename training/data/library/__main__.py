"""Build a fresh library from local originals and the three pinned CCPD split files."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from training import file_sha256

from ..manifest import REF_SCHEMA
from ..paths import SPLITS, settings, task_keys
from . import ARCHIVES
from .catalog import catalog, crop_manifests
from .mixed import mixed
from .scan import scan

PROTOCOLS = {
    "ccpd2019": ("test", "six official subsets; full paths including cross-subset repeats"),
    "ccpd2020": ("test", "upstream green test directory"),
    "crpd": ("test", "upstream single, double and multi test scenes"),
    "cblprd": ("val", "synthetic validation only"),
}


def fingerprint(path):
    """Same manifest + ordered image fingerprint as manifest.audit. Full check runs separately."""
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256")
    count = plates = crops = 0
    with path.open(encoding="utf-8") as stream:
        for item in map(json.loads, stream):
            count += 1
            ref = item.get("schema") == REF_SCHEMA
            plates += 1 if ref else len(item["plates"])
            crops += ref or item["kind"] == "crop"
            digest.update(bytes.fromhex(item["sha256"]))
    if not plates:
        raise ValueError(f"No labels in {path}")
    result = dict(images=count, plates=plates, sha256=digest.hexdigest())
    if crops:
        result.update(crops=crops, scenes=count - crops)
    return result


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def describe(dest):
    summary = {"schema": "lpr/v2", "datasets": {}, "benchmarks": {}, "tasks": {}}
    for key, (split, note) in PROTOCOLS.items():
        folder = dest / "datasets" / key
        meta = json.loads((folder / "dataset.json").read_bytes())
        index = folder / "index.jsonl"
        if file_sha256(index) != meta["index_sha256"]:
            raise ValueError(f"Changed {key} index")
        groups = Counter()
        ids = set()
        invalid = plates = repaired = 0
        with index.open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                repaired += sum("original_corners" in p for p in row["plates"])
                if row["origin_split"] == split:
                    groups[row["subset"]] += 1
                    ids.add(row["sha256"])
                    plates += len(row["plates"])
                    invalid += int("issues" in row)
        protocol = dict(
            source=key,
            origin_split=split,
            description=note,
            groups=groups,
            images=groups.total(),
            distinct_files=len(ids),
            plates=plates,
            flagged_images=invalid,
            index_sha256=meta["index_sha256"],
            archive_sha256=meta["sha256"],
        )
        summary["benchmarks"][key] = protocol
        summary["datasets"][key] = {**meta, "reordered_quads": repaired}
        save(dest / "benchmarks" / (key + ".json"), protocol)
    for task, name in (("detector", "detection"), ("recognition", "recognition")):
        folder = dest / "manifests" / name
        counts = {s: fingerprint(folder / s / "labels.jsonl") for s in SPLITS}
        with (folder / "train/labels.jsonl").open() as rows:
            schema = json.loads(next(rows)).get("schema", "plate/v1")
        save(folder / "metadata/dataset.json", dict(task=task, schema=schema, splits=counts))
        summary["tasks"][task] = counts
    stats = json.loads((dest / "metadata/mixed.json").read_bytes())
    stats["counts"] = task_keys(stats["counts"])
    summary["mixed"] = stats
    save(dest / "metadata/release.json", summary)
    return summary


def build(root, lists):
    directories = ("datasets", "benchmarks", "metadata", "manifests")
    if any((root / d).exists() for d in directories):
        raise FileExistsError("Choose a fresh library root containing only originals/")
    with TemporaryDirectory(dir=root, prefix=".build-") as temp:
        dest = Path(temp)
        cache = dest / "cache"
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda key: scan(root, cache, key), ARCHIVES))
        for key in ARCHIVES:
            catalog(cache, root / "originals", dest, key, lists)
        # Generate the synthetic split lists even on ZIP-only hosts.
        synthetic = dest / "datasets/cblprd"
        crop_manifests(root, synthetic / "index.jsonl", synthetic / "crops")
        mixed(dest, root / "originals")
        describe(dest)
        for name in directories:
            (dest / name).rename(root / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=settings().root)
    parser.add_argument("--split-dir", type=Path, required=True)
    args = parser.parse_args()
    build(args.root.expanduser().resolve(), args.split_dir)
