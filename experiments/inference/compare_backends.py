"""Paired CPU comparison on a reproducible sample from the real scene benchmarks."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from apps.shared.inference.native_photo import evaluate_frame, single_model
from training import MODELS, file_sha256
from training.benchmark import load_image, official_rows
from training.data.library import official_index
from training.data.manifest import check_corners
from training.data.paths import settings
from training.evaluate import iou
from training.inference import Detector, RecognitionModel, rectify


def sample(root, source, limit, seed):
    protocol = json.loads((root / "benchmarks" / f"{source}.json").read_bytes())
    index = official_index(root, source)
    if file_sha256(index) != protocol["index_sha256"]:
        raise ValueError(f"Changed source index: {source}")
    rng = random.Random(seed)
    rows = []
    for i, row in enumerate(official_rows(index, protocol["origin_split"])):
        if i < limit:
            rows.append(row)
        else:
            j = rng.randrange(i + 1)
            if j < limit:
                rows[j] = row
    return rows, protocol["index_sha256"]


def compare_boxes(python, native, counts):
    remaining = list(native)
    counts["python_boxes"] += len(python)
    counts["native_boxes"] += len(native)
    for quad, _, _ in sorted(python, key=lambda box: -box[1]):
        overlap, index = max(((iou(quad, n[0]), i) for i, n in enumerate(remaining)), default=(0, -1))
        if overlap >= 0.5:
            other = remaining.pop(index)[0]
            counts["matched_boxes"] += 1
            counts["sum_corner_distance_px"] += float(np.linalg.norm(quad - other, axis=1).sum())


def compare_source(root, source, rows, worker, detector, reader):
    counts = Counter()
    digest = hashlib.sha256()
    for row in rows:
        digest.update((row["member"] + "\n").encode())
        counts["plates"] += len(row["plates"])
        image = load_image(root, source, row)
        if image is None:
            continue
        targets = []
        for plate in row["plates"]:
            if not plate["number"]:
                continue
            try:
                check_corners(plate["corners"], row["width"], row["height"])
            except ValueError:
                continue
            targets.append(plate)
        quads = [(p["corners"], p.get("double_row")) for p in targets]
        boxes, reads = evaluate_frame(worker, image, quads, reader.size)
        if detector is not None:
            compare_boxes(detector.detect(image), boxes, counts)
        for plate, (native, tensor) in zip(targets, reads, strict=True):
            crop = rectify(image, plate["corners"], reader.size)
            expected = plate["number"]
            legacy = reader.read(crop, double_row=plate.get("double_row"))[0]
            # Recover the uint8 input to isolate preprocessing from ONNX and sequence decoding.
            pixels = tensor.transpose(1, 2, 0)
            bgr = (pixels * 0.193 + 0.588) * 255 if reader.ctc else (pixels[:, :, ::-1] + 1) * 127.5
            bgr = np.uint8(np.clip(np.rint(bgr), 0, 255))
            same_input = reader.read(bgr)[0]
            counts["same_input_disagree"] += same_input != native
            if reader.recognizer != "cnn_ctc_ref" or not plate.get("double_row"):
                counts["crop_pairs"] += 1
                counts["crop_mean_abs_sum"] += float(cv2.absdiff(crop, bgr).mean())
            counts["read"] += 1
            counts["python_exact"] += legacy == expected
            counts["native_exact"] += native == expected
            counts["different_text"] += legacy != native
            counts["gained"] += native == expected and legacy != expected
            counts["lost"] += native != expected and legacy == expected
    matched = counts["matched_boxes"]
    pairs = counts["crop_pairs"]
    return dict(
        images=len(rows),
        sample_sha256=digest.hexdigest(),
        **counts,
        mean_corner_distance_px=counts["sum_corner_distance_px"] / (4 * matched) if matched else None,
        mean_crop_abs_255=counts["crop_mean_abs_sum"] / pairs if pairs else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--detector-models", type=Path, default=MODELS)
    parser.add_argument("--recognizer")
    parser.add_argument("--ocr-only", action="store_true", help="skip repeated detector comparisons")
    parser.add_argument("--per-source", type=int, default=64)
    parser.add_argument("--seed", type=int, default=3912)
    parser.add_argument("--root", type=Path, default=settings().root)
    args = parser.parse_args()
    if args.per_source < 1:
        parser.error("--per-source must be positive")
    cv2.setNumThreads(1)
    detector = Detector(args.detector_models, threads=1)
    reader = RecognitionModel(args.models, recognizer=args.recognizer, threads=1)
    report = dict(
        protocol="paired-raw-scene/v1",
        recognizer=reader.recognizer,
        weights=file_sha256(reader.path),
        detector=file_sha256(detector.path),
        seed=args.seed,
        per_source=args.per_source,
        compare_detector=not args.ocr_only,
        sources={},
    )
    with single_model(detector.path, reader.path, ocr_only=args.ocr_only) as worker:
        for source in ("ccpd2019", "ccpd2020", "crpd"):
            rows, index = sample(args.root, source, args.per_source, args.seed)
            result = compare_source(
                args.root, source, rows, worker, None if args.ocr_only else detector, reader
            )
            report["sources"][source] = dict(index_sha256=index, **result)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
