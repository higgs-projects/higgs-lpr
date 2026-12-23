"""Versioned, model-independent rules for annotated plate evaluation."""

import json
from pathlib import Path

from training import file_sha256

REVIEW = Path(__file__).with_name("crpd_review.json")
SOURCES = ("clpd", "crpd", "ccpd2020", "cblprd", "ccpd2019")
PROTOCOL = "ocr/v2"


def required(plates):
    return plates - plates // 200


def review(key, spec):
    """Only apply the audit to the exact original release. Never infer labels from predictions."""
    if key != "crpd":
        return {}
    data = json.loads(REVIEW.read_bytes())
    if data["index_sha256"] != spec["index_sha256"] or data["split"] != spec.get(
        "origin_split", spec.get("split")
    ):
        return {}
    result = {}
    for item in data["unresolved"]:
        identity = item["member"], item["plate_index"]
        if identity in result or not item["reason"]:
            raise ValueError("Inconsistent review metadata")
        result[identity] = item
    return result


def excluded(row, index, audit):
    item = audit.get((row.get("member"), index))
    if not item:
        return False
    if item["sha256"] != row["sha256"] or item["original"] != row["plates"][index]["number"]:
        raise ValueError("Annotation no longer matches review")
    return True


def protocol(audit, layout="annotated"):
    return dict(version=PROTOCOL, layout=layout, review_sha256=file_sha256(REVIEW) if audit else None)


def read_plate(model, crop, double_row):
    """Only the reference 78-class model needs explicit double-row rearrangement."""
    if double_row and model.recognizer == "cnn_ctc_ref":
        return model.read(crop, double_row=True)
    return model.read(crop)


def predict(model, crop, double_row):
    """Keep raw-crop comparisons reproducible. Extra pass only for reference double rows."""
    number, color, confidence = read_plate(model, crop, double_row)
    raw = model.read(crop)[0] if double_row and model.recognizer == "cnn_ctc_ref" else number
    return (number, color, confidence), raw


def internal_counts(counts):
    return (
        counts.get("rectified", 0) + counts.get("crops", 0),
        counts.get("recognition_exact", 0) + counts.get("crop_exact", 0),
    )
