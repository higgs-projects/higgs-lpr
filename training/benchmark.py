"""Measure whole-number OCR from upstream crops or annotated corners, before detection errors."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import batched, islice
from pathlib import Path

import cv2
import numpy as np

from . import MODELS, file_sha256
from .cli import positive_int
from .data.custom import test_catalog
from .data.library import ARCHIVES, official_index, periods
from .data.library.storage import ArchiveImage
from .data.paths import settings
from .evaluation import SOURCES, review
from .evaluation import protocol as evaluation_protocol
from .evaluation.metrics import PrefixMetrics
from .evaluation.scoring import measure, metrics
from .evaluation.scoring import record as record
from .evaluation.scoring import targets as targets
from .geometry.crop import Cropper, add_options
from .inference import RecognitionModel
from .recognition import ONNX_RECOGNIZERS


def load_image(root, key, row):
    if key == "custom":
        raw = (root / row["image"]).read_bytes()
    else:
        raw = ArchiveImage.from_index(root, row).read_bytes()
    if row["source"] != key or hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError("Image differs from the indexed source")
    if not raw:
        return None
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)


def official_rows(index, split):
    with index.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            if row["origin_split"] == split:
                yield row


def lighting_score(counts, period):
    plates, exact = counts["plates"], counts["exact"]
    errors_per_200 = {"day": 1, "night": 3}.get(period)
    target = plates - plates * errors_per_200 // 200 if plates and errors_per_200 else None
    return dict(
        plates=plates,
        exact=exact,
        accuracy=exact / plates if plates else None,
        required_exact=target,
        meets_target=exact >= target if target is not None else None,
    )


def benchmark(
    root,
    key,
    models=None,
    limit=None,
    *,
    recognizer=None,
    workers=1,
    box=False,
    ptn=None,
    by_province=False,
    layout="annotated",
    diagnostic=False,
    on_predictions=None,
    on_progress=None,
):
    if diagnostic and key != "custom":
        raise ValueError("--diagnostic is only valid for custom")
    cropper = Cropper(box=box, ptn=ptn)
    geometry = "original_crop" if key == "cblprd" else cropper.mode
    recognition = RecognitionModel(models or MODELS, recognizer=recognizer, threads=1 if workers > 1 else 2)
    name, digest = recognition.recognizer, file_sha256(recognition.path)

    time_digest = None
    times = {}
    if key == "custom":
        root = settings(root=root).tasks.get("custom", root / "datasets/custom")
        protocol, rows = test_catalog(root, model=digest, ocr_role="diagnostic" if diagnostic else "test")
        if not rows:
            if diagnostic:
                raise ValueError("No diagnostic custom images with plate labels.")
            if protocol["ocr_roles"]["diagnostic"] or protocol["ocr_roles"]["unverified"]:
                raise ValueError(
                    "No independent custom OCR samples. Check training.data.custom_history "
                    "or use --diagnostic for overlaps and unverified history."
                )
            raise ValueError("No labelled custom/test images. Import a reviewed batch or add test crops.")
        if protocol["kinds"]["crop"]:
            geometry = "original_crop" + (f"+{cropper.mode}" if protocol["kinds"]["scene"] else "")
    else:
        protocol = json.loads((root / "benchmarks" / f"{key}.json").read_bytes())
        release = json.loads((root / "metadata/release.json").read_bytes())
        index = official_index(root, key)
        if protocol != release["benchmarks"][key] or file_sha256(index) != protocol["index_sha256"]:
            raise ValueError("Protocol or source index changed")
        times = periods(index.parent)
        if times:
            time_digest = file_sha256(index.parent / "time_of_day.jsonl")
        rows = official_rows(index, protocol["origin_split"])
    if layout not in ("annotated", "raw"):
        raise ValueError("Unknown plate layout protocol")
    audit = review(key, protocol)

    def process(row):
        image = load_image(root, key, row)
        local = PrefixMetrics() if by_province else None
        predictions = [] if on_predictions is not None else None
        return (
            row["subset"],
            times.get(row["sha256"], row.get("time_of_day", "unknown")),
            measure(
                row, image, recognition, cropper, local, audit=audit, layout=layout, predictions=predictions
            ),
            local,
            predictions,
        )

    total, groups = Counter(), defaultdict(Counter)
    lighting = defaultdict(Counter)
    provinces = PrefixMetrics() if by_province else None
    with ThreadPoolExecutor(workers) as pool:
        for chunk in batched(islice(rows, limit), max(64, 4 * workers)):
            for row, output in zip(chunk, pool.map(process, chunk), strict=True):
                subset, period, result, local, predictions = output
                if on_predictions is not None:
                    # Deliver valid plates in source order, independent of thread completion order.
                    on_predictions(row, predictions)
                if by_province:
                    provinces.merge(local)
                groups[subset].update(result)
                lighting[period if period in ("day", "night") else "unknown"].update(result)
            if on_progress is not None:
                on_progress(sum(g["plates"] for g in groups.values()),
                            sum(g["exact"] for g in groups.values()), protocol["plates"])
    for counts in groups.values():
        total.update(counts)
    if limit is None and (
        total["plates"] != protocol["plates"]
        or total["unresolved"] != len(audit)
        or {k: v["images"] for k, v in groups.items()} != protocol["groups"]
    ):
        raise ValueError("Upstream denominator changed")
    scores = {period: lighting_score(lighting[period], period) for period in ("day", "night", "unknown")}
    if diagnostic or limit is not None or scores["unknown"]["plates"]:
        for score in scores.values():
            score.update(required_exact=None, meets_target=None)
    return dict(
        **({"custom_history": protocol["history"]} if key == "custom" else {}),
        task="annotated_crop_ocr",
        evaluation=evaluation_protocol(audit, layout),
        geometry=geometry,
        ptn_sha256=cropper.digest if geometry != "original_crop" else None,
        source=key,
        split=protocol["origin_split"],
        limited=limit is not None,
        recognizer=name,
        recognition_sha256=digest,
        runtime="onnx-cpu",
        index_sha256=protocol["index_sha256"],
        total=metrics(total),
        time_of_day_sha256=time_digest,
        time_of_day=scores,
        subsets={name: metrics(value) for name, value in groups.items()},
        **(provinces.report() if by_province else {}),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=(*ARCHIVES, "custom", "all"))
    parser.add_argument("--diagnostic", action="store_true", help="score only non-independent custom cases")
    parser.add_argument("--root", type=Path, default=settings().root)
    parser.add_argument(
        "--recognizer", choices=ONNX_RECOGNIZERS, help="override the ONNX recognition model selection"
    )
    parser.add_argument("--layout", choices=("annotated", "raw"), default="annotated")
    parser.add_argument("--models", type=Path, help="ONNX export or shared model directory")
    parser.add_argument("--workers", type=positive_int, default=1)
    parser.add_argument("--by-province", action="store_true", help="report prefix and whole-plate accuracy")
    parser.add_argument("--output", type=Path, help="write one JSON file per dataset into this directory")
    parser.add_argument("--limit", type=positive_int, help="smoke test on the first N images only")
    add_options(parser)
    args = parser.parse_args()
    if args.diagnostic and args.source != "custom":
        parser.error("--diagnostic is only valid for custom")
    sources = SOURCES if args.source == "all" else (args.source,)
    if args.output:
        args.output = args.output.expanduser()
        args.output.mkdir(parents=True, exist_ok=True)
    if args.workers > 1:
        cv2.setNumThreads(1)
    results = {}
    for key in sources:
        result = benchmark(
            args.root.expanduser().resolve(),
            key,
            args.models.expanduser() if args.models else None,
            args.limit,
            recognizer=args.recognizer,
            workers=args.workers,
            box=args.box,
            ptn=args.ptn,
            by_province=args.by_province,
            layout=args.layout,
            diagnostic=args.diagnostic,
        )
        results[key] = result
        if args.output:
            geometry = ".ptn" if args.ptn else ".box" if args.box else ""
            suffix = (".province" if args.by_province else "") + (".limited" if args.limit else "")
            label = f"{key}.diagnostic" if args.diagnostic else key
            path = args.output / f"{label}{geometry}.{args.layout}{suffix}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            tmp.replace(path)
            print(label, result["recognizer"], result["total"], flush=True)
    if not args.output:
        print(
            json.dumps(
                results if args.source == "all" else results[args.source], ensure_ascii=False, indent=2
            )
        )
