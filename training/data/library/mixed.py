"""Build a leakage-checked project split independently of the complete benchmark indexes."""

import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import batched

import cv2
import numpy as np

from training.inference import rectify

from ..manifest import SPLITS, plate_ref, record, write_line
from .storage import ArchiveImage

RANK = {"train": 0, "val": 1, "test": 2, "holdout": 3}
SEED = 842


def role(row):
    split = row["origin_split"]
    if row["source"] == "cblprd":
        return "holdout" if split == "val" else None
    if split != "unassigned":
        return split
    if row["subset"] != "base":
        return "holdout"
    number = row["plates"][0]["number"]
    value = hashlib.sha256(f"{SEED}:{number}".encode()).digest()
    return "val" if int.from_bytes(value[:8], "big") % 100 < 10 else "train"


def identifiers(row):
    yield row["sha256"]
    for plate in row["plates"]:
        if plate["number"]:
            yield plate["number"]


def members(dest):
    for key in ("cblprd", "ccpd2020", "crpd", "ccpd2019"):
        with (dest / "datasets" / key / "index.jsonl").open(encoding="utf-8") as source:
            for row in map(json.loads, source):
                split = role(row)
                if split:
                    yield split, row


def reserve(entries):
    """Reserve all held-out IDs, even for plates in a rejected or multi-plate photo."""
    priority = {}
    for split, row in entries:
        for key in identifiers(row):
            priority[key] = max(priority.get(key, -1), RANK[split])
    return priority


def exclusion(row, split, priority):
    if row.get("issues"):
        return "annotation"
    if any(priority[key] > RANK[split] for key in identifiers(row)):
        return "reserved"
    return None


def rectified(scene, index, raw):
    sha = hashlib.sha256(raw).hexdigest()
    image = f"images/rectified/{sha[:2]}/{sha}.png"
    plate = {**scene["plates"][index], "corners": None}
    row = record(image, sha, 160, 64, [plate], split=scene["split"], source=scene["source"], kind="crop")
    return dict(**row, scene_sha256=scene["sha256"], plate_index=index)


def convert(job):
    split, row, originals = job
    raw = ArchiveImage(originals, row["source"], row["member"], row["sha256"]).read_bytes()
    return project_image(split, row, raw)


def project_image(split, row, raw):
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError("Archive no longer matches catalog")
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None or im.shape[:2] != (row["height"], row["width"]):
        return split, row, None, []
    scene = record(
        row["member"],
        row["sha256"],
        row["width"],
        row["height"],
        row["plates"],
        split=split,
        source=row["source"],
    )
    scene.update(storage="originals", subset=row["subset"], origin_split=row["origin_split"])
    crops = []
    for idx, plate in enumerate(row["plates"]):
        ok, buf = cv2.imencode(".png", rectify(im, plate["corners"]))
        if not ok:
            raise ValueError("Failed to encode crop")
        data = buf.tobytes()
        crop = rectified(scene, idx, data)
        crop.update(subset=row["subset"], origin_split=row["origin_split"])
        crops.append((crop, data))
    return split, row, scene, crops


def mixed(dest, originals, workers=6):
    cv2.setNumThreads(1)
    priority = reserve(members(dest))
    counts, skipped = Counter(), Counter()
    seen, crop_ids = set(), set()
    tasks = {"detector": dest / "manifests/detection", "recognition": dest / "manifests/recognition"}
    with ExitStack() as stack:

        def writer(path):
            path.parent.mkdir(exist_ok=True, parents=True)
            return stack.enter_context(path.open("x", encoding="utf-8"))

        log = writer(dest / "metadata/exclusions.jsonl")
        outputs = {
            (name, split): writer(folder / split / "labels.jsonl")
            for name, folder in tasks.items()
            for split in SPLITS
        }

        def omit(row, reason, split):
            skipped[reason] += 1
            write_line(
                log,
                dict(
                    source=row["source"],
                    member=row["member"],
                    sha256=row["sha256"],
                    split=split,
                    reason=reason,
                ),
            )

        def jobs():
            for split, row in members(dest):
                if split == "holdout":
                    continue
                reason = exclusion(row, split, priority)
                if reason or row["sha256"] in seen:
                    omit(row, reason or "duplicate_image", split)
                    continue
                seen.add(row["sha256"])
                yield split, row, originals

        pool = stack.enter_context(ThreadPoolExecutor(workers))
        total = 0
        for batch in batched(jobs(), 96):
            for split, row, scene, crops in pool.map(convert, batch):
                if scene is None:
                    omit(row, "decode", split)
                    continue
                hashes = {r["sha256"] for r, _ in crops}
                if len(hashes) != len(crops) or not hashes.isdisjoint(crop_ids):
                    omit(row, "duplicate_crop", split)
                    continue
                crop_ids.update(hashes)
                write_line(outputs["detector", split], scene)
                counts["detector/" + split + "/" + row["source"]] += 1
                # Keep the deterministic PNG identity for deduplication and old split
                # fingerprints. Linked pixels are read from the original scene on demand.
                for crop, _ in crops:
                    write_line(outputs["recognition", split], plate_ref(scene, crop["plate_index"], crop["sha256"]))
                    counts["recognition/" + split + "/" + row["source"]] += 1
                total += 1
                if total % 10000 == 0:
                    print(total, "scenes", len(crop_ids), "crops", flush=True)
    stats = dict(seed=SEED, counts=counts, excluded=skipped)
    (dest / "metadata/mixed.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats, flush=True)
    return tasks
