"""Optional CBLPRD plate-only training supplement. Never fabricate detector labels."""

import hashlib
import json
import random
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path

from training import ALPHABET, COLORS, PROVINCES, file_sha256

from .library.storage import crop_input
from .manifest import SPLITS, SUFFIXES, PlateSample, load, number_id, record, records, write_line

TYPES = {
    "黑色车牌": "黑",
    "单层黄牌": "黄",
    "双层黄牌": "黄",
    "普通蓝牌": "蓝",
    "拖拉机绿牌": "绿",
    "新能源大型车": "绿",
    "新能源小型车": "绿",
}


def annotation(label, kind):
    return dict(
        number=label,
        color=TYPES[kind],
        double_row={"双层黄牌": True, "单层黄牌": False}.get(kind),
        corners=None,
        plate_type=kind,
    )


def image_path(root, filename):
    path = (root / filename).resolve()
    if Path(filename).is_absolute() or not path.is_relative_to(root) or path.suffix.lower() not in SUFFIXES:
        raise ValueError("Expected a local image under the CBLPRD root")
    return path


def entries(path):
    with path.open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            parts = line.strip().rsplit(None, 2)
            if len(parts) != 3 or parts[2] not in TYPES:
                raise ValueError(f"{path.name} line {i}: expected image, plate and known CBLPRD type")
            yield parts[0], parts[1].upper(), parts[2]


def candidates(root, split):
    """Retain the official file order so seeded draws work with either layout."""
    if (root / "train.txt").is_file():
        for filename, label, kind in entries(root / f"{split}.txt"):
            yield filename, label, kind, None
        return
    for path, item in records(root, split):
        if item.get("source") != "cblprd" or item.get("kind") != "crop" or len(item["plates"]) != 1:
            raise ValueError("Expected a CBLPRD crop")
        plate = item["plates"][0]
        yield path.relative_to(root), plate["number"], plate["plate_type"], item["sha256"]


def targeted(pool, support, counts):
    """Serve the least represented type first, favouring provinces with few real IDs."""
    cells = defaultdict(lambda: defaultdict(list))
    cost = {p: sqrt(max(200, support[p])) for p in PROVINCES}
    for item in pool:
        _, number, kind, _ = item
        if number[:1] in cost:
            cells[kind][number[0]].append(item)
    used = Counter()
    while cells:
        kind = min(cells, key=counts.__getitem__)
        groups = cells[kind]
        first = min(groups, key=lambda p: (used[kind, p] + 1) * cost[p])
        before = counts[kind]
        yield groups[first].pop()
        used[kind, first] += counts[kind] - before
        if not groups[first]:
            del groups[first]
        if not groups:
            del cells[kind]


def reserve(root, reserved, *, labels_only=False):
    blocked, seen = reserved
    for filename, label, _, digest in candidates(root, "val"):
        blocked.add(label)
        if digest:
            seen.add(digest)
        else:
            path = image_path(root, filename)
            if not labels_only or path.is_file():
                seen.add(file_sha256(path))


def prepare(
    root,
    data,
    manifest,
    per_type,
    seed,
    *,
    quota=None,
    support=None,
    reserved=None,
    color_ids=(),
    holdout=None,
):
    """Preflight only. Filter against every real split and the synthetic validation IDs."""
    root = root.resolve()
    if reserved is None:
        blocked, seen = (set(holdout[0]), set(holdout[1])) if holdout else (set(), set())
        for split in SPLITS:
            for path, item in records(data, split):
                blocked.update(p["number"] for p in item["plates"])
                seen.add(item.get("sha256") or file_sha256(path))
        # Older non-recipe imports may ship validation names without the images.
        reserve(root, (blocked, seen), labels_only=quota is None)
    else:
        blocked, seen = reserved
    pool = list(candidates(root, "train"))
    random.Random(seed).shuffle(pool)
    counts = Counter()
    if quota is not None:
        pool = targeted(pool, support, counts)
    with manifest.open("x", encoding="utf-8") as f:
        for filename, label, kind, expected in pool:
            if (
                (quota is None and counts[kind] >= per_type)
                or label in blocked
                or number_id(label) in color_ids
            ):
                continue
            if len(label) not in (7, 8) or not set(label) <= set(ALPHABET[1:]):
                continue
            path = image_path(root, filename)
            raw = crop_input(root, path, "train", expected).read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if expected is not None and expected != digest:
                raise ValueError("CBLPRD input changed")
            if digest in seen:
                continue
            seen.add(digest)
            blocked.add(label)
            counts[kind] += 1
            h, w = load(raw).shape[:2]
            plate = annotation(label, kind)
            write_line(
                f,
                record(
                    path.relative_to(root), digest, w, h, [plate], split="train", source="cblprd", kind="crop"
                ),
            )
            if sum(counts.values()) == (quota if quota is not None else len(TYPES) * per_type):
                break
    if quota is not None and sum(counts.values()) != quota:
        raise ValueError(f"Not enough disjoint CBLPRD crops: need {quota}, found {sum(counts.values())}")
    if not counts:
        raise ValueError("No disjoint CBLPRD training crops found")
    return dict(counts=dict(counts), sha256=file_sha256(manifest))


def samples(root, manifest):
    with manifest.open(encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            path = (root / p["image"]).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError("CBLPRD path escaped root")
            path = crop_input(root, path, "train", p["sha256"])
            if hashlib.sha256(path.read_bytes()).hexdigest() != p["sha256"]:
                raise ValueError("CBLPRD input changed")
            plate = p["plates"][0]
            yield PlateSample(path, None, plate["number"], COLORS.index(plate["color"]))
