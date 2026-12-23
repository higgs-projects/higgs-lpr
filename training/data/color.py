"""Check colour supervision against the active splits before training."""

import json

import cv2

from training import COLORS, file_sha256

from .manifest import SPLITS, audit, load, number_id, records

GROUPS = ("train", "val")


def references(data, extra):
    images, numbers = {}, {}

    def register(split, item, sha):
        images[sha] = split
        for plate in item["plates"]:
            key = number_id(plate["number"])
            if numbers.setdefault(key, split) != split:
                raise ValueError("Conflicting reference number assignments")

    for split in SPLITS:
        for path, item in records(data, split):
            register(split, item, item.get("sha256") or file_sha256(path))
    if extra:
        with extra.open(encoding="utf-8") as stream:
            for item in map(json.loads, stream):
                register("train", item, item["sha256"])

    return images, numbers


def prepare(root, data, extra=None):
    """Recheck the active run's split boundaries, including custom paths and synthetic draws."""
    summary = audit(root, splits=GROUPS, color_only=True)
    published = root / "metadata/dataset.json"
    if published.is_file() and json.loads(published.read_bytes())["splits"] != summary:
        raise ValueError("Colour dataset changed since publication")
    images, numbers = references(data, extra=extra)
    for split in GROUPS:
        for _, item in records(root, split):
            role = images.get(item["sha256"])
            key = item["plates"][0].get("number_sha256")
            if role not in (None, split) or numbers.get(key) not in (None, split):
                raise ValueError("Colour data overlaps another split. Rebuild against the active dataset.")
    return summary


def crops(root, split, size=(160, 64), *, excluded=()):
    for path, item in records(root, split):
        if split == "train" and item["sha256"] in excluded:
            continue
        plate = item["plates"][0]
        yield cv2.resize(load(path), size), COLORS.index(plate["color"])
