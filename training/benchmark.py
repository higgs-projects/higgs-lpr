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

from . import ALPHABET, MODELS, file_sha256
from .cli import positive_int
from .data.library import ARCHIVES
from .data.library.storage import ArchiveImage
from .data.manifest import check_corners
from .data.paths import settings
from .geometry.crop import Cropper, add_options
from .inference import Reader, rectify
from .recognition import INPUTS, outcome


def targets(row, image):
    """Keep failed inputs in the denominator for both single- and dual-scale readers."""
    counts = Counter(
        images=1, flagged_images=int(bool(row.get("issues"))), plates=len(row["plates"]), evaluated=0, exact=0
    )
    valid = []
    for plate in row["plates"]:
        number = plate["number"]
        if not number:
            counts["missing_number"] += 1
            continue
        if image is None:
            counts["unreadable"] += 1
            continue
        quad = None
        if row["source"] != "cblprd":
            try:
                check_corners(plate["corners"], row["width"], row["height"])
            except ValueError:
                counts["invalid_corners"] += 1
                continue
            quad = plate["corners"]
        valid.append((number, quad))
    return counts, valid


def record(counts, expected, predicted, alphabet):
    counts["evaluated"] += 1
    if any(c not in alphabet or c == "#" for c in expected):
        counts["outside_vocabulary"] += 1
        return
    error = outcome(expected, predicted)
    counts["exact" if error == "ok" else f"wrong_{error}"] += 1


def measure(row, image, reader, cropper=rectify):
    counts, valid = targets(row, image)
    for number, quad in valid:
        crop = image if quad is None else cropper(image, quad, reader.size)
        predicted, _, _ = reader.read(crop)
        record(counts, number, predicted, reader.alphabet)
    return counts


def metrics(counts):
    n = counts["plates"]
    accuracy = counts["exact"] / n if n else None
    # 99.5% allows one miss per complete group of 200 annotated plates.
    required = n - n // 200
    return dict(
        counts,
        exact_per_plate=accuracy,
        required_995=required,
        additional_exact=max(0, required - counts["exact"]),
        gap_pp=round(99.5 - 100 * accuracy, 6) if n else None,
    )


def load_image(root, key, row):
    raw = ArchiveImage(root / "originals", key, row["member"]).read_bytes()
    if row["source"] != key or hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError("Image differs from the indexed source")
    if not raw:
        return None
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)


def score_teacher(model, examples, groups, batch, device):
    import torch

    from .recognition.dual_scale_transformer.correction import CharacterCorrector, compare
    from .recognition.dual_scale_transformer.data import tensor
    from .recognition.labels import decode

    paired = isinstance(getattr(model, "corrector", None), CharacterCorrector)
    with torch.inference_mode():
        for chunk in batched(examples, batch):
            subsets, numbers, small, large = zip(*chunk, strict=True)
            inputs = [tensor(np.stack(images)[..., ::-1].copy(), device) for images in (small, large)]
            if paired:
                output, raw, _ = model(*inputs, details=True)
                raw = raw.cpu().numpy()
                if not np.isfinite(raw).all():
                    raise ValueError("Non-finite raw teacher output")
                before = decode(raw)
            else:
                output = model(*inputs)
            logits = output.characters.cpu().numpy()
            if not np.isfinite(logits).all():
                raise ValueError("Non-finite teacher output")
            for i, (subset, expected, predicted) in enumerate(
                zip(subsets, numbers, decode(logits), strict=True)
            ):
                record(groups[subset], expected, predicted, ALPHABET)
                if paired:
                    compare(groups[subset], expected, before[i], predicted)


def benchmark(
    root,
    key,
    models=None,
    limit=None,
    *,
    teacher=None,
    recognizer=None,
    device="cpu",
    batch=64,
    workers=1,
    box=False,
    ptn=None,
):
    cropper = Cropper(box=box, ptn=ptn)
    protocol = json.loads((root / "benchmarks" / f"{key}.json").read_bytes())
    release = json.loads((root / "metadata/release.json").read_bytes())
    index = root / "datasets" / key / "index.jsonl"
    if protocol != release["benchmarks"][key] or file_sha256(index) != protocol["index_sha256"]:
        raise ValueError("Protocol or source index changed")
    if teacher is None:
        reader = Reader(models or MODELS, recognizer=recognizer, threads=1 if workers > 1 else 2)
        name, digest = reader.recognizer, file_sha256(reader.path)
    else:
        from .recognition.dual_scale_transformer.data import views
        from .recognition.dual_scale_transformer.evaluate import load_run

        model, info = load_run(teacher, device)
        name, digest = "dual_scale_transformer", info["checkpoint"]

    def process(row):
        image = load_image(root, key, row)
        subset = row["subset"]
        if teacher is None:
            return subset, measure(row, image, reader, cropper), []
        counts, valid = targets(row, image)
        return (
            subset,
            counts,
            [
                (subset, number, *views(image, cropper.corners(image, quad) if quad is not None else None))
                for number, quad in valid
            ],
        )

    total, groups = Counter(), defaultdict(Counter)
    with index.open(encoding="utf-8") as source, ThreadPoolExecutor(workers) as pool:
        rows = (row for row in map(json.loads, source) if row["origin_split"] == protocol["origin_split"])
        for chunk in batched(islice(rows, limit), max(batch, 4 * workers)):
            examples = []
            for subset, result, plates in pool.map(process, chunk):
                groups[subset].update(result)
                examples.extend(plates)
            if examples:
                score_teacher(model, examples, groups, batch, device)
    for counts in groups.values():
        total.update(counts)
    if limit is None and (
        total["plates"] != protocol["plates"]
        or {k: v["images"] for k, v in groups.items()} != protocol["groups"]
    ):
        raise ValueError("Upstream denominator changed")
    return dict(
        task="annotated_crop_ocr",
        geometry="original_crop" if key == "cblprd" else cropper.mode,
        ptn_sha256=cropper.digest if key != "cblprd" else None,
        source=key,
        split=protocol["origin_split"],
        limited=limit is not None,
        recognizer=name,
        recognition_sha256=digest,
        runtime="onnx-cpu" if teacher is None else f"torch-{device}",
        index_sha256=protocol["index_sha256"],
        total=metrics(total),
        subsets={name: metrics(value) for name, value in groups.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=(*ARCHIVES, "all"))
    parser.add_argument("--root", type=Path, default=settings().root)
    parser.add_argument("--recognizer", choices=INPUTS, help="override the ONNX reader selection")
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--models", type=Path, help="directory with the ONNX reader and interface.json")
    backend.add_argument("--teacher", type=Path, help="trained DualScaleTransformer recognition directory")
    parser.add_argument("--workers", type=positive_int, default=1)
    parser.add_argument(
        "--device", choices=("cpu", "mps", "cuda"), default="cpu", help="DualScaleTransformer only"
    )
    parser.add_argument("--batch", type=positive_int, default=64, help="DualScaleTransformer batch size")
    parser.add_argument("--output", type=Path, help="write one JSON file per dataset into this directory")
    parser.add_argument("--limit", type=positive_int, help="smoke test on the first N images only")
    add_options(parser)
    args = parser.parse_args()
    if args.teacher and args.recognizer:
        parser.error("--recognizer is for ONNX models only")
    if not args.teacher and args.device != "cpu":
        parser.error("--device mps/cuda requires --teacher")
    sources = ("clpd", "crpd", "ccpd2020", "cblprd", "ccpd2019") if args.source == "all" else (args.source,)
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
            teacher=args.teacher.expanduser() if args.teacher else None,
            workers=args.workers,
            box=args.box,
            ptn=args.ptn,
            device=args.device,
            batch=args.batch,
        )
        results[key] = result
        if args.output:
            geometry = ".ptn" if args.ptn else ".box" if args.box else ""
            suffix = ".limited" if args.limit else ""
            path = args.output / f"{key}{geometry}{suffix}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            tmp.replace(path)
            print(key, result["recognizer"], result["total"], flush=True)
    if not args.output:
        print(
            json.dumps(
                results if args.source == "all" else results[args.source], ensure_ascii=False, indent=2
            )
        )
