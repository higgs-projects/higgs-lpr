"""Score held-out detection, number and colour recognition, and the full cascade."""

import json
from collections import Counter

import cv2
import numpy as np

from . import file_sha256
from .data.manifest import load, records
from .data.paths import task_keys, task_name
from .inference import Detector, Reader, rectify


def iou(a, b):
    a, b = np.float32(a), np.float32(b)
    intersection, _ = cv2.intersectConvexConvex(a, b)
    return intersection / (cv2.contourArea(a) + cv2.contourArea(b) - intersection)


def test_records(root, tasks):
    if not tasks:
        yield from records(root, "test")
        return
    for key in ("detector", "recognition"):
        if key in tasks:
            yield from records(tasks[key], "test")


def score_plate(counts, reader, crop, target, *, original=False):
    number, color, _ = reader.read(crop)
    counts["crops" if original else "rectified"] += 1
    counts["crop_exact" if original else "recognition_exact"] += number == target["number"]
    if target.get("color"):
        counts["color_labels"] += 1
        counts["color_correct"] += color == target["color"]


def score_detections(counts, detections, image, targets, reader):
    """Greedy matching by confidence. A ground-truth plate can match only once."""
    remaining = list(targets)
    for quad, _, double in sorted(detections, key=lambda detection: -detection[1]):
        counts["predictions"] += 1
        overlap, index = max(
            ((iou(quad, target["corners"]), i) for i, target in enumerate(remaining)), default=(0.0, -1)
        )
        if overlap < 0.5:
            continue
        target = remaining.pop(index)
        counts["matched"] += 1
        counts["layout_correct"] += double == target["double_row"]
        if reader:
            number, _, _ = reader.read(rectify(image, quad, reader.size))
            counts["cascade_exact"] += number == target["number"]


def metrics(counts, detector, reader):
    def rate(numerator, denominator):
        return counts[numerator] / counts[denominator] if counts[denominator] else None

    scores = {}
    if detector:
        scores.update(
            precision=rate("matched", "predictions"),
            recall=rate("matched", "plates"),
            layout_accuracy=rate("layout_correct", "matched"),
        )
    if reader:
        scores["recognition_accuracy"] = rate("recognition_exact", "rectified")
        scores["color_accuracy"] = rate("color_correct", "color_labels")
        if counts["crops"]:
            scores["crop_accuracy"] = rate("crop_exact", "crops")
    if detector and reader:
        scores["cascade_accuracy"] = rate("cascade_exact", "plates")
    return scores


def evaluate(run, root, data, *, tasks=None):
    meta = json.loads((run / "run.json").read_text())
    if meta["data"] is not None and task_keys(meta["data"]) != data:
        raise ValueError("Split changed since training")
    models = run / "models"
    for name, expected in meta["artifacts"].items():
        if file_sha256(models / name) != expected:
            raise ValueError(f"Changed model artifact: {name}")
    targets = {task_name(key) for key in meta["checkpoints"]}
    detector = Detector(models) if "detector" in targets else None
    reader = Reader(models) if "recognition" in targets else None

    counts = Counter()
    for path, item in test_records(root, tasks):
        targets = item["plates"]
        if item.get("kind") == "crop":
            if reader:
                score_plate(counts, reader, load(path), targets[0], original="scene_sha256" not in item)
            continue
        image = load(path)
        counts["images"] += 1
        counts["plates"] += len(targets)
        # With separate task datasets, the reader already receives all rectified plates.
        if reader and not tasks:
            for target in targets:
                score_plate(counts, reader, rectify(image, target["corners"], reader.size), target)
        if detector:
            score_detections(counts, detector.detect(image), image, targets, reader)

    test = {key: summary["test"] for key, summary in data.items()} if tasks else data["test"]
    report = {
        "test": test,
        "artifacts": meta["artifacts"],
        "counts": counts,
        "metrics": metrics(counts, detector, reader),
    }
    if reader:
        report["recognizer"] = reader.recognizer
    output = json.dumps(report, indent=2)
    (run / "test.json").write_text(output)
    print(output)
