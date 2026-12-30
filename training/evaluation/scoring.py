"""Shared denominators and diagnostics for benchmarks and paired studies."""

from collections import Counter

from training import PROVINCES
from training.data.manifest import check_corners
from training.inference import rectify
from training.recognition import outcome
from training.recognition.sequence_metrics import sequence_counts

from . import excluded, predict, required
from .metrics import PrefixMetrics


def targets(row, image, provinces=None, *, details=False, audit=None):
    """Keep invalid annotations and unreadable images in the denominator."""
    counts = Counter(
        images=1, flagged_images=int(bool(row.get("issues"))), plates=len(row["plates"]), evaluated=0, exact=0
    )
    valid = []
    for index, plate in enumerate(row["plates"]):
        omit = excluded(row, index, audit or {})
        if omit:
            counts["unresolved"] += 1
        number = plate["number"]
        if not number:
            counts["missing_number"] += 1
            continue
        if provinces is not None and number[0] in PROVINCES:
            provinces.plates[number[0]] += 1
        if image is None:
            counts["unreadable"] += 1
            continue
        quad = None
        if row["source"] != "cblprd" and not (row["source"] == "custom" and row["kind"] == "crop"):
            try:
                check_corners(plate["corners"], row["width"], row["height"])
            except ValueError:
                counts["invalid_corners"] += 1
                continue
            quad = plate["corners"]
        if details:
            valid.append((number, quad, plate.get("double_row") is True, omit, index))
        else:
            valid.append((number, quad))
    return counts, valid


def record(counts, expected, predicted, alphabet, provinces=None, *, raw=None, omit=False):
    counts["evaluated"] += 1
    if isinstance(provinces, PrefixMetrics):
        provinces.predict(expected, predicted)
    if provinces is not None and expected[0] in PROVINCES:
        provinces.prefix[expected[0]] += int(expected[0] == predicted[:1])
    if any(c not in alphabet or c == "#" for c in expected):
        counts["outside_vocabulary"] += 1
        return False
    counts["raw_exact"] += int((predicted if raw is None else raw) == expected)
    if omit:
        counts["unresolved_exact"] += int(predicted == expected)
    sequence_counts(counts, expected, predicted)
    error = outcome(expected, predicted)
    counts["exact" if error == "ok" else f"wrong_{error}"] += 1
    if provinces is not None and expected[0] in PROVINCES and error == "ok":
        provinces.exact[expected[0]] += 1
    return error == "ok"


def measure(row, image, recognition, cropper=rectify, provinces=None, *, audit=None, layout="annotated",
            predictions=None, hits=None):
    counts, valid = targets(row, image, provinces, details=True, audit=audit)
    for number, quad, double, omit, index in valid:
        crop = image if quad is None else cropper(image, quad, recognition.size)
        (predicted, _, _), raw = predict(recognition, crop, double and layout == "annotated")
        if predictions is not None:
            predictions.append((number, predicted))
        correct = record(counts, number, predicted, recognition.alphabet, provinces, raw=raw, omit=omit)
        if hits is not None and correct:
            hits.add(index)
    return counts


def metrics(counts):
    n = counts["plates"]
    accuracy = counts["exact"] / n if n else None
    # 99.5% allows one miss per complete group of 200 annotated plates.
    target = required(n)
    valid = n - counts.get("unresolved", 0)
    correct = counts["exact"] - counts.get("unresolved_exact", 0)
    raw = counts.get("raw_exact", counts["exact"])
    return dict(
        counts,
        exact_per_plate=accuracy,
        raw_crop=dict(plates=n, exact=raw, accuracy=raw / n if n else None),
        reviewed=dict(
            plates=valid,
            exact=correct,
            accuracy=correct / valid if valid else None,
            excluded=n - valid,
            required_995=required(valid),
        ),
        required_995=target,
        additional_exact=max(0, target - counts["exact"]),
        gap_pp=round(99.5 - 100 * accuracy, 6) if n else None,
    )
