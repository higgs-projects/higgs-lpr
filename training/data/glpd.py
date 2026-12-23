"""GLPD is a labelled, synthetic OCR source. Never include it in road evaluation."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np

from training import PROVINCES, file_sha256

from .library.storage import GLPD_ARCHIVE, ArchiveImage
from .manifest import PlateSample, canonical_number, number_id, write_line
from .paths import settings

LABELS = "GLPD_1000_31_label.txt"


def inputs(originals):
    return {name: file_sha256(originals / name) for name in (GLPD_ARCHIVE, LABELS)}


def build(originals, folder):
    digests = inputs(originals)
    labels = {}
    with (originals / LABELS).open(encoding="utf-8-sig") as stream:
        for line in stream:
            name, number = line.split()
            if name in labels or Path(name).name != name or not name.endswith(".png"):
                raise ValueError("Invalid or repeated GLPD label filename")
            labels[name] = canonical_number(number)
    index = folder / "index.jsonl"
    prefixes = Counter()
    with ZipFile(originals / GLPD_ARCHIVE) as archive, index.open("x", encoding="utf-8") as out:
        for item in archive.infolist():
            if item.is_dir():
                continue
            parent, _, name = item.filename.rpartition("/")
            if parent != "GLPD_1000_31" or name not in labels or not 0 < item.file_size < 16 * 1024**2:
                raise ValueError("Unexpected or repeated GLPD member")
            number = labels.pop(name)
            raw = archive.read(item)
            image = cv2.imdecode(
                np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
            )
            if image is None or min(image.shape[:2]) < 10:
                raise ValueError("Invalid GLPD image")
            h, w = image.shape[:2]
            prefixes[number[0]] += 1
            write_line(
                out,
                dict(
                    source="glpd",
                    member=item.filename,
                    sha256=hashlib.sha256(raw).hexdigest(),
                    role="synthetic",
                    width=w,
                    height=h,
                    plates=[dict(number=number, color=None, double_row=None, corners=None)],
                ),
            )
    if labels or prefixes != Counter(dict.fromkeys(PROVINCES, 1000)):
        raise ValueError("GLPD_1000_31 requires 1,000 labelled images per province")
    info = dict(
        source="glpd",
        task="recognition",
        archive=GLPD_ARCHIVE,
        files=digests,
        images=prefixes.total(),
        prefixes=prefixes,
        index_sha256=file_sha256(index),
        repository="https://github.com/ICIG2021-187/GLPD",
        role="synthetic",
    )
    (folder / "dataset.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return info


def check(folder, originals, *, full=False):
    info = json.loads((folder / "dataset.json").read_bytes())
    if (
        info["source"] != "glpd"
        or info["files"] != inputs(originals)
        or info["index_sha256"] != file_sha256(folder / "index.jsonl")
    ):
        raise ValueError("GLPD archive, labels or index changed")
    if full:
        with TemporaryDirectory() as tmp:
            if build(originals, Path(tmp)) != info:
                raise ValueError("GLPD index differs from original files")
    return info


def prepare(folder, originals, manifest, quota, seed, reserved, color_ids):
    info = check(folder, originals)
    blocked, seen = reserved
    with (folder / "index.jsonl").open(encoding="utf-8") as stream:
        pool = list(map(json.loads, stream))
    random.Random(seed).shuffle(pool)
    buckets = {p: [] for p in PROVINCES}
    for row in pool:
        number = row["plates"][0]["number"]
        if number in blocked or row["sha256"] in seen or number_id(number) in color_ids:
            continue
        blocked.add(number)
        seen.add(row["sha256"])
        buckets[number[0]].append(row)
    if sum(map(len, buckets.values())) < quota:
        raise ValueError("Not enough disjoint GLPD plates")
    counts = Counter()
    with manifest.open("x", encoding="utf-8") as out:
        while counts.total() < quota:
            for prefix, rows in buckets.items():
                if rows:
                    write_line(out, rows.pop())
                    counts[prefix] += 1
                    if counts.total() == quota:
                        break
    return dict(index_sha256=info["index_sha256"], sha256=file_sha256(manifest), prefixes=counts)


def samples(originals, manifest):
    with manifest.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            path = ArchiveImage(originals, "glpd", row["member"])
            yield PlateSample(path, None, row["plates"][0]["number"], -1, row["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    config = settings(root=args.root)
    target = config.tasks.get("glpd", config.root / "datasets/glpd")
    if target.exists():
        parser.error(f"Refusing to overwrite {target}. Verify with training check --source glpd")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "glpd"
        stage.mkdir()
        report = build(config.root / "originals", stage)
        stage.rename(target)
        print(json.dumps(report, ensure_ascii=False, indent=2))
