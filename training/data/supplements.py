"""Index the upstream plate_color and OpenITS V3.1 archives independently of the base release."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np

from training import MODELS, file_sha256
from training.bundle import detector_path
from training.inference import Detector

from .library.storage import COLOR, PERFORMANCE, SUPPLEMENTS
from .manifest import audit, canonical_number, check_corners, number_id, record, write_line
from .paths import settings

COLORS = dict(black="黑", blue="蓝", green="绿", white="白", yellow="黄")


def scan(root, cache, sources=SUPPLEMENTS):
    """Cache only measurements, without writing crops or modifying original files."""
    cv2.setNumThreads(1)
    detector = Detector(MODELS, threads=1) if "openits" in sources else None
    cache.mkdir(parents=True, exist_ok=True)
    for archive in (name for source in sources for name in SUPPLEMENTS[source]):
        path = root / "originals" / archive
        digest = file_sha256(path)
        dest = cache / (digest + ".jsonl")
        with ZipFile(path, metadata_encoding="gbk") as z:
            names = [f.filename for f in z.infolist() if not f.is_dir()]
            if len(set(names)) != len(names):
                raise ValueError(f"Duplicate member name in {archive}")

            def inspect(name):
                member = Path(name)
                if (
                    member.is_absolute()
                    or ".." in member.parts
                    or member.suffix.lower() != ".jpg"
                    or z.getinfo(name).file_size > 64 * 1024**2
                ):
                    raise ValueError(f"Unexpected member: {name}")
                raw = z.read(name)
                image = cv2.imdecode(
                    np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
                )
                if image is None:
                    raise ValueError(f"Unreadable member: {name}")
                h, w = image.shape[:2]
                row = dict(
                    archive=archive, member=name, width=w, height=h, sha256=hashlib.sha256(raw).hexdigest()
                )
                if archive == COLOR:
                    split, color = member.parts[:2]
                    if split not in ("train", "val"):
                        raise ValueError(name)
                    return dict(row, origin_split=split, color=COLORS[color])
                group = member.parts[1]
                row["subset"] = group
                if archive == PERFORMANCE:
                    return dict(row, origin_split="performance", level=member.parts[2], sample=member.stem)
                row.update(number=member.stem.upper(), origin_split="functional")
                for scale in (384, 640, 960):
                    hits = detector.detect(image, long_side=scale)
                    for quad, score, double in sorted(hits, key=lambda hit: -hit[1]):
                        try:
                            check_corners(quad, w, h)
                        except ValueError:
                            continue
                        row.update(corners=quad.round(3).tolist(), score=round(score, 6), double_row=double)
                        if score >= 0.65:
                            return row
                        break
                return row

            with dest.open("w", encoding="utf-8") as out, ThreadPoolExecutor(4) as pool:
                for i, row in enumerate(pool.map(inspect, names), 1):
                    write_line(out, row)
                    if not i % 1000:
                        print(archive, i, flush=True)
            print(archive, len(names), digest, flush=True)


def exclusions(root):
    """Use the same public, corrected, internal and custom holdouts as the OCR sampler."""
    from training.sampling.sampler import isolation

    args = argparse.Namespace(library_root=root, cblprd=root / "datasets/cblprd")
    return isolation(args, root / "manifests/recognition")


def annotate(row, reserved, color_ids, reviewed):
    """Take text exclusively from filenames. A predicted quadrilateral is not a detector target."""
    number = row.pop("number")
    manual = reviewed.pop(row["sha256"], None)
    if manual:
        row.update(corners=manual["corners"], double_row=manual["double_row"])
        row.pop("score", None)
    corners = row.pop("corners", None)
    row["geometry_source"] = "review" if manual else "detector" if corners else None
    row["plates"] = [dict(number=number, corners=corners, color=None, double_row=row.pop("double_row", None))]
    if number in reserved[0] or row["sha256"] in reserved[1] or number_id(number) in color_ids:
        return "holdout"
    try:
        canonical_number(number)
    except ValueError:
        return "unsupported_number"
    if not corners:
        return "missing_geometry"
    check_corners(corners, row["width"], row["height"])
    return None


def build(root, stage, source, reserved, color_ids, reviewed):
    folder = stage / "datasets" / source
    color = source == "plate_color"
    splits = ("train", "val") if color else ("train",)
    archives, rows, seen = {}, [], {}
    for name in SUPPLEMENTS[source]:
        original = root / "originals" / name
        (stage / "originals" / name).hardlink_to(original)
        archives[name] = file_sha256(original)
        with (stage / (archives[name] + ".jsonl")).open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                key = row["sha256"]
                split = row["origin_split"] if color else "train"
                reason = None
                if name == PERFORMANCE:
                    split = "performance"
                    row["plates"] = []
                elif color:
                    label = row.pop("color")
                    row["plates"] = [dict(number=None, color=label, corners=None)]
                    if key in seen:
                        if seen[key] != (split, label):
                            raise ValueError("Conflicting colour labels or split")
                        reason = "duplicate"
                    elif min(row["width"], row["height"]) < 10:
                        reason = "too_small"
                    elif key in reserved[1]:
                        reason = "holdout"
                    seen[key] = split, label
                else:
                    reason = annotate(row, reserved, color_ids, reviewed)
                row.update(
                    record(
                        f"images/{key[:2]}/{key}.jpg",
                        key,
                        row["width"],
                        row["height"],
                        row["plates"],
                        split=split,
                        source=source,
                        kind="color" if color else "scene",
                    )
                )
                if reason:
                    row["excluded"] = reason
                rows.append(row)
    folder.mkdir(parents=True)
    with (folder / "index.jsonl").open("w", encoding="utf-8") as out:
        for row in rows:
            write_line(out, row)
    active = [r for r in rows if "excluded" not in r]
    for split in splits:
        (folder / split).mkdir()
        with (folder / split / "labels.jsonl").open("w", encoding="utf-8") as out:
            for row in active:
                if row["split"] == split:
                    write_line(out, row)
    summary = audit(folder, splits=splits, workers=4, color_only=color)
    info = dict(
        source=source,
        task="color" if color else "recognition",
        archives=archives,
        index_sha256=file_sha256(folder / "index.jsonl"),
        images=len(rows),
        splits=summary,
        excluded=Counter(r["excluded"] for r in rows if "excluded" in r),
        manifests={s: file_sha256(folder / s / "labels.jsonl") for s in splits},
    )
    if not color:
        info.update(
            url="https://www.openits.cn/cat-msxjusbl/164",
            usage="non-commercial; credit OpenITS",
            geometry=Counter(r["geometry_source"] for r in active if r["split"] == "train"),
            detector_sha256=file_sha256(detector_path(MODELS)),
            performance=Counter(r["subset"] for r in active if r["split"] == "performance"),
        )
    with (folder / "dataset.json").open("w", encoding="utf-8") as out:
        write_line(out, info)
    if color:
        (folder / "metadata").mkdir()
        (folder / "metadata/dataset.json").symlink_to("../dataset.json")
    print(source, summary, info["excluded"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--source", choices=SUPPLEMENTS, help="Import just one optional dataset")
    parser.add_argument(
        "--review", type=Path, help="Reviewed geometry JSONL with sha256, corners, double_row"
    )
    args = parser.parse_args()
    root = settings(root=args.root).root
    if not (root / "metadata/release.json").is_file():
        parser.error("Build the base library first")
    sources = [args.source] if args.source else SUPPLEMENTS
    for source in sources:
        target = root / "datasets" / source
        if target.exists() or target.is_symlink():
            parser.error(f"Refusing to overwrite {target}")
    reviewed = {}
    if args.review:
        with args.review.open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                reviewed[row["sha256"]] = row
    with TemporaryDirectory(dir=root) as directory:
        stage = Path(directory)
        (stage / "originals").mkdir()
        scan(root, stage, sources)
        reserved, color_ids, _ = exclusions(root)
        for source in sources:
            build(root, stage, source, reserved, color_ids, reviewed)
        if reviewed:
            raise ValueError("Unused geometry corrections")
        for source in sources:
            (stage / "datasets" / source).rename(root / "datasets" / source)


if __name__ == "__main__":
    main()
