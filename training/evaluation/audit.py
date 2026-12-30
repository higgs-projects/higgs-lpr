"""Compute optimistic limits from original annotations, without running a model."""

import json
from collections import Counter

from training import file_sha256
from training.artifacts import read
from training.data.library import official_index
from training.data.manifest import check_corners
from training.recognition import ONNX_RECOGNIZERS

from . import SOURCES, excluded, protocol, required, review


def audit_source(root, source, models):
    spec = read(root / "benchmarks" / f"{source}.json")
    path = official_index(root, source)
    if (
        spec != read(root / "metadata/release.json")["benchmarks"][source]
        or file_sha256(path) != spec["index_sha256"]
    ):
        raise ValueError(f"{source}: changed benchmark")
    audit = review(source, spec)
    labels = {key: Counter() for key in models}
    n = removed = 0
    alphabets = {key: set(ONNX_RECOGNIZERS[key].alphabet) - {"#"} for key in models}
    with path.open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            if row["origin_split"] != spec["origin_split"]:
                continue
            for i, plate in enumerate(row["plates"]):
                n += 1
                omit = excluded(row, i, audit)
                removed += omit
                text = plate.get("number")
                reason = "missing_number" if not text else None
                if text and source != "cblprd":
                    try:
                        check_corners(plate["corners"], row["width"], row["height"])
                    except ValueError:
                        reason = "invalid_corners"
                for key, alphabet in alphabets.items():
                    issue = reason or ("outside_vocabulary" if not alphabet.issuperset(text) else None)
                    if issue:
                        labels[key][issue] += 1
                        labels[key]["misses"] += 1
                        labels[key]["reviewed_misses"] += not omit
    if n != spec["plates"] or removed != len(audit):
        raise ValueError(f"{source}: incomplete audit")

    def ceiling(total, errors):
        return dict(
            plates=total,
            maximum=total - errors,
            accuracy=(total - errors) / total if total else None,
            required=required(total),
            reachable=bool(total and total - errors >= required(total)),
        )

    return dict(
        index_sha256=spec["index_sha256"],
        evaluation=protocol(audit),
        unresolved=removed,
        models={
            key: dict(
                issues=c,
                official=ceiling(n, c["misses"]),
                reviewed=ceiling(n - removed, c["reviewed_misses"]),
            )
            for key, c in labels.items()
        },
    )


def audit(root, models, sources=SOURCES):
    return {key: audit_source(root, key, models) for key in sources}
