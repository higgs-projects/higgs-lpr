"""Index the CLPR tarball in place. Keep upstream labels, folder splits and synthetic plates distinct."""

import argparse
import hashlib
import json
import tarfile
from collections import Counter
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from training import PROVINCES, file_sha256

from .manifest import PlateSample, canonical_number, number_id, write_line
from .paths import settings

ARCHIVE = "clpr_images.tar.gz"
REVISION = "eaae10b211c604230a4e7b8fb3ba6fb5aa9e629f"
DIGESTS = {
    ARCHIVE: "18db29c4581a1e0ba08d89a3ec8ee77ab718d07c1ce21b7dbc685b3a7550e7fa",
    "train.txt": "5413201608f68cf025d6f886e3bc1b0f60b2df5f8b007614e1265da27c104f69",
    "val.txt": "27d1d8a06f5f8514f3c599cc55cd487262cf64b5c5647a1c07f1c90e2c3d42af",
    "double_train.txt": "c5525b4b6c54d15f6b364816cf41b9a1fb05b79325d1cb4b32a1a2f64a761f8b",
    "double_val.txt": "b6e54d808452c84d8a102ea3b7511e8cf9e0c26f29d7bde04b2b9b3aa4f1b136",
}


def verify_inputs(originals):
    for name, digest in DIGESTS.items():
        path = originals / name if name == ARCHIVE else originals / "clpr_labels" / name
        if path.resolve() != path or file_sha256(path) != digest:
            raise ValueError(f"CLPR revision mismatch: {name}")


def annotations(folder):
    labels = {}
    for split in ("train", "val"):
        for double in (False, True):
            path = folder / (("double_" if double else "") + split + ".txt")
            with path.open(encoding="utf-8-sig") as stream:
                for line in stream:
                    name, number, *tags = line.split()
                    subset = str(PurePosixPath(name).parent)
                    valid = ("CBLPRD_double",) if double else ("base", "modelscope/train", "modelscope/val")
                    member = "images/" + name
                    if subset not in valid or tags != (["双层黄牌"] if double else []) or member in labels:
                        raise ValueError(f"Unexpected or repeated CLPR label in {path.name}")
                    labels[member] = split, subset, canonical_number(number)
    return labels


def images(archive, members=None):
    """Sequential access. No archive-controlled paths are written to disk."""
    with tarfile.open(archive, "r|gz", bufsize=1024 * 1024) as stream:
        for entry in stream:
            if entry.isdir():
                continue
            if not entry.isfile() or not 0 < entry.size <= 16 * 1024**2:
                raise ValueError("Unexpected CLPR archive member")
            if members is None or entry.name in members:
                with stream.extractfile(entry) as image:
                    yield entry.name, image.read()


def build(originals, folder):
    verify_inputs(originals)
    labels = annotations(originals / "clpr_labels")
    groups, roles, issues = Counter(), Counter(), Counter()
    index = folder / "index.jsonl"
    with index.open("x", encoding="utf-8") as out:
        for member, raw in images(originals / ARCHIVE):
            if member not in labels:
                raise ValueError("Unlabelled or repeated CLPR archive member")
            split, subset, number = labels.pop(member)
            image = cv2.imdecode(
                np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
            )
            h, w = image.shape[:2] if image is not None else (0, 0)
            double = subset == "CBLPRD_double"
            holdout = split == "val" or subset == "modelscope/val"
            role = "holdout" if holdout else ("synthetic" if double else "train")
            if min(w, h) < 10:
                issues["invalid_image"] += 1
            groups[f"{split}/{subset}"] += 1
            roles[role] += 1
            write_line(
                out,
                dict(
                    source="clpr",
                    origin_split=split,
                    subset=subset,
                    role=role,
                    member=member,
                    sha256=hashlib.sha256(raw).hexdigest(),
                    width=w,
                    height=h,
                    plates=[
                        dict(
                            number=number,
                            color="黄" if double else None,
                            double_row=True if double else None,
                            corners=None,
                        )
                    ],
                ),
            )
    if labels:
        raise ValueError(f"Missing {len(labels)} CLPR images")
    info = dict(
        source="clpr",
        task="recognition",
        archive=ARCHIVE,
        revision=REVISION,
        repository="https://huggingface.co/datasets/richjjj/chinese_license_plate_rec",
        sha256=DIGESTS[ARCHIVE],
        files=DIGESTS,
        index_sha256=file_sha256(index),
        images=groups.total(),
        groups=groups,
        roles=roles,
        issues=issues,
    )
    (folder / "dataset.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return info


def check(folder, originals, *, full=False, index_only=False):
    info = json.loads((folder / "dataset.json").read_bytes())
    if (
        info["source"] != "clpr"
        or info["revision"] != REVISION
        or info["files"] != DIGESTS
        or info["index_sha256"] != file_sha256(folder / "index.jsonl")
    ):
        raise ValueError("CLPR source index or revision changed")
    if full:
        with TemporaryDirectory() as work:
            if build(originals, Path(work)) != info:
                raise ValueError("CLPR index differs from the original archive")
    elif not index_only:
        verify_inputs(originals)
    return info


def rows(folder):
    with (folder / "index.jsonl").open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def reserve(folder, reserved):
    numbers, images_seen = reserved
    for row in rows(folder):
        if row["role"] == "holdout":
            images_seen.add(row["sha256"])
            numbers.add(row["plates"][0]["number"])


def collect(folder, originals, reserved, color_ids):
    """Keep just the selected compressed JPEGs in memory for random access across all epochs."""
    blocked, seen = reserved
    selected, excluded, origins, prefixes = {}, Counter(), Counter(), Counter()
    digest = hashlib.sha256()
    for row in rows(folder):
        number = row["plates"][0]["number"]
        if row["role"] != "train":
            excluded[row["role"]] += 1
        elif row["origin_split"] != "train" or row["subset"] not in ("base", "modelscope/train"):
            raise ValueError("Unexpected CLPR training assignment")
        elif min(row["width"], row["height"]) < 10 or number[0] not in PROVINCES:
            excluded["invalid_or_special"] += 1
        elif number in blocked or row["sha256"] in seen or number_id(number) in color_ids:
            excluded["reserved_or_duplicate"] += 1
        else:
            blocked.add(number)
            seen.add(row["sha256"])
            selected[row["member"]] = (number, row["sha256"])
            digest.update(bytes.fromhex(row["sha256"]))
            prefixes[number[0]] += 1
            origins[row["subset"]] += 1
    pool = []
    for member, raw in images(originals / ARCHIVE, selected):
        number, sha = selected.pop(member)
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError("Selected CLPR image changed")
        pool.append(PlateSample(raw, None, number, -1, sha))
    if selected:
        raise ValueError("Missing selected CLPR images")
    return pool, dict(
        images=len(pool),
        origins=origins,
        prefixes=prefixes,
        excluded=excluded,
        revision=REVISION,
        sha256=digest.hexdigest(),
        index_sha256=file_sha256(folder / "index.jsonl"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    config = settings(root=args.root)
    target = config.tasks.get("clpr", config.root / "datasets/clpr")
    if target.exists():
        parser.error(f"Refusing to overwrite {target}. Verify with training check --source clpr")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "clpr"
        stage.mkdir()
        report = build(config.root / "originals", stage)
        stage.rename(target)
        print(json.dumps(report, ensure_ascii=False, indent=2))
