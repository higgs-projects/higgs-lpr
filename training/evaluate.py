"""Score held-out detection, number and colour recognition, and the full cascade."""

import json
from collections import Counter, defaultdict

import cv2
import numpy as np

from . import file_sha256
from .data.manifest import (
    LEGACY_CROP_SIZE,
    SceneIndex,
    linked_crop,
    load,
    records,
    rectification_metadata,
    subset_key,
)
from .data.paths import scene_folders, task_keys, task_name
from .evaluation import internal_counts, read_plate
from .evaluation import protocol as evaluation_protocol
from .evaluation.metrics import PrefixMetrics
from .evaluation.progress import EvaluationProgress
from .inference import Detector, RecognitionModel, rectify
from .recognition.sequence_metrics import sequence_counts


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


def score_plate(counts, recognition, crop, target, *, original=False, meter=None):
    number, color, _ = read_plate(recognition, crop, target.get("double_row"))
    if meter is not None:
        meter.update([target["number"]], [number], [number == target["number"]])
    sequence_counts(counts, target["number"], number)
    counts["crops" if original else "rectified"] += 1
    counts["crop_exact" if original else "recognition_exact"] += number == target["number"]
    if color is not None and target.get("color"):
        counts["color_labels"] += 1
        counts["color_correct"] += color == target["color"]


def score_detections(counts, detections, image, targets, recognition):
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
        if recognition:
            number, _, _ = read_plate(recognition, rectify(image, quad, recognition.size), double)
            counts["cascade_exact"] += number == target["number"]


def metrics(counts, detector, recognition):
    def rate(numerator, denominator):
        return counts[numerator] / counts[denominator] if counts[denominator] else None

    scores = {}
    if detector:
        scores.update(
            precision=rate("matched", "predictions"),
            recall=rate("matched", "plates"),
            layout_accuracy=rate("layout_correct", "matched"),
        )
    if recognition:
        scores["recognition_accuracy"] = rate("recognition_exact", "rectified")
        scores["color_accuracy"] = rate("color_correct", "color_labels")
        if counts["crops"]:
            scores["crop_accuracy"] = rate("crop_exact", "crops")
    if detector and recognition:
        scores["cascade_accuracy"] = rate("cascade_exact", "plates")
    return scores


def grouped_scores(buckets, detector, recognition):
    """Aggregate each example once per axis, never average percentages."""
    total = Counter()
    subsets, times = defaultdict(Counter), defaultdict(Counter)
    for (subset, period), counts in buckets.items():
        total.update(counts)
        subsets[subset].update(counts)
        times[period].update(counts)

    def report(counts):
        return dict(counts=counts, metrics=metrics(counts, detector, recognition))

    return (
        total,
        {k: report(v) for k, v in subsets.items()},
        {k: report(times[k]) for k in ("day", "night", "unknown")},
    )


def evaluate(run, root, data, *, tasks=None, scenes=None):
    meta = json.loads((run / "run.json").read_text())
    if meta["data"] is not None and task_keys(meta["data"]) != data:
        raise ValueError("Split changed since training")
    models = run / "models"
    for name, expected in meta["artifacts"].items():
        if file_sha256(models / name) != expected:
            raise ValueError(f"Changed model artifact: {name}")
    targets = {task_name(key) for key in meta["checkpoints"]}
    detector = Detector(models) if "detector" in targets else None
    recognition = RecognitionModel(models) if "recognition" in targets else None
    parents = None
    protocol = meta.get("rectification")
    if recognition:
        if scenes is None:
            scenes = (
                scene_folders(tasks["recognition"], tasks.get("detector")) if tasks else scene_folders(root)
            )
        parents = SceneIndex(scenes, "test")
        if protocol is not None:
            # Earlier crop runs pinned only the crop manifest, without a scene fingerprint.
            pinned = None if protocol["mode"] == "crop" and not protocol["scene_manifests"] else scenes
            if rectification_metadata(pinned, recognition.size, mode=protocol["mode"]) != protocol:
                raise ValueError("Recognition input size or scene manifests changed since training")

    buckets = defaultdict(Counter)
    meter = PrefixMetrics()
    progress = EvaluationProgress(run, "internal") if recognition and meta.get("args", {}).get("formal") else None
    budget = data.get("recognition", data)["test"]["plates"] if progress else None
    seen = correct = 0
    for path, item in test_records(root, tasks):
        period = item.get("time_of_day")
        counts = buckets[subset_key(item), period if period in ("day", "night") else "unknown"]
        targets = item["plates"]
        if progress:
            before, hits = internal_counts(counts)
        if item.get("kind") == "crop":
            if recognition:
                if linked_crop(item):
                    # Legacy inference performs its own resize after the original 160 x 64 projection.
                    size = recognition.size if protocol and protocol["mode"] == "scene" else LEGACY_CROP_SIZE
                    crop = parents.resolve(item).read(size)
                else:
                    crop = load(path)
                score_plate(
                    counts, recognition, crop, targets[0], original="scene_sha256" not in item, meter=meter
                )
                if progress:
                    n, exact = internal_counts(counts)
                    seen += n - before
                    correct += exact - hits
                    progress(seen, correct, budget)
            continue
        image = load(path)
        counts["images"] += 1
        counts["plates"] += len(targets)
        # With separate task datasets, the recognizer already receives all rectified plates.
        if recognition and not tasks:
            for target in targets:
                score_plate(
                    counts,
                    recognition,
                    rectify(image, target["corners"], recognition.size),
                    target,
                    meter=meter,
                )
            if progress:
                n, exact = internal_counts(counts)
                seen += n - before
                correct += exact - hits
                progress(seen, correct, budget)
        if detector:
            score_detections(counts, detector.detect(image), image, targets, recognition)

    counts, subsets, times = grouped_scores(buckets, detector, recognition)
    test = {key: summary["test"] for key, summary in data.items()} if tasks else data["test"]
    report = {
        "test": test,
        "subsets": subsets,
        "time_of_day": times,
        "artifacts": meta["artifacts"],
        "counts": counts,
        "metrics": metrics(counts, detector, recognition),
    }
    if recognition:
        n, correct = internal_counts(counts)
        report.update(evaluation=evaluation_protocol({}), **meter.report())
        report["metrics"]["whole_plate_accuracy"] = correct / n if n else None
        report["recognizer"] = recognition.recognizer
        if protocol is not None:
            report["rectification"] = protocol
    output = json.dumps(report, indent=2)
    (run / "test.json").write_text(output)
    print(output)
