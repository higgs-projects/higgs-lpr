"""Paired CPU-only replay of the native still-image pipeline. No training/checkpoint reads."""

import argparse
import hashlib
import json
import random
import struct
import subprocess
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from apps.shared.inference import generate_rules as rules
from training import file_sha256
from training.data import custom
from training.data.library.storage import ArchiveImage
from training.data.paths import settings

HERE = Path(__file__).resolve().parent
SOURCES = ("clpd", "crpd", "ccpd2019", "ccpd2020")
ARMS = (
    "glareScan",
    "dimBoost",
    "expand",
    "glareCTC",
    "singleRow",
    "policeRetry",
    "formatRetry",
    "correctZero",
)
SEED = 3912


def records(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def blocked(root):
    # Union of scene and crop IDs, including parent scene hashes of historical crops.
    hashes, plates = set(), set()

    def reserve(row):
        hashes.add(row["sha256"])
        if "scene_sha256" in row:
            hashes.add(row["scene_sha256"])
        for plate in row["plates"]:
            if plate.get("number"):
                plates.add(plate["number"].strip().upper())
            if plate.get("number_sha256"):
                hashes.add(plate["number_sha256"])

    folder = (root / "datasets/custom").resolve()
    if folder.is_dir():
        for path in custom.manifests(folder):
            for row in records(path):
                reserve(row)
        for split in ("train", "val", "test"):
            for _, row in custom.loose(folder, split):
                reserve(row)
    for path in [
        *(
            root / "manifests" / task / split / "labels.jsonl"
            for task in ("recognition", "detection")
            for split in ("train", "val")
        ),
        *(root / "datasets" / name / "index.jsonl" for name in ("clpr", "glpd")),
    ]:
        for row in records(path):
            reserve(row)
    return hashes, plates


def special(plate):
    return plate["number"].endswith("警") or plate["number"][1:2] == "O" or plate["double_row"]


def multiple_plates(root, hashes, numbers):
    # Discard the whole scene if even a distractor overlaps. Pick one rare target before inference.
    for row in records(root / "datasets/crpd/index.jsonl"):
        if (
            row["origin_split"] != "test"
            or row.get("issues")
            or len(row["plates"]) < 2
            or row["sha256"] in hashes
        ):
            continue
        labels = {p["number"].strip().upper() for p in row["plates"]}
        if not labels.isdisjoint(numbers) or any(
            hashlib.sha256(n.encode()).hexdigest() in hashes for n in labels
        ):
            continue
        target = next((p for p in row["plates"] if special(p)), None)
        if target and cv2.isContourConvex(np.float32(target["corners"])):
            numbers.update(labels)
            hashes.add(row["sha256"])
            yield {**row, "target": target}


def guide_samples(rows):
    # Freeze selection using only image metadata. The test is a static camera-path probe.
    count = Counter()
    for row in rows:
        corners = np.float32(row["plates"][0]["corners"])
        x, y = corners.mean(axis=0) / [row["width"], row["height"]]
        if abs(x - 0.5) < 0.39 and abs(y - 0.5) < 0.18:
            if row.get("extra") or count[row["source"]] < 8:
                count[row["source"]] += 1
                yield row


def select(root, per_source, mode="photo"):
    hashes, numbers = blocked(root)
    audit = {"excluded_hashes": len(hashes), "excluded_numbers": len(numbers)}
    chosen, rare = [], []
    for source in SOURCES:
        counts = Counter()
        candidates = []
        split = "holdout" if source == "clpd" else "test"
        for row in records(root / "datasets" / source / "index.jsonl"):
            if row["origin_split"] != split or len(row["plates"]) != 1 or row.get("issues"):
                continue
            plate = row["plates"][0]
            text = (plate.get("number") or "").strip().upper()
            if not text or not plate.get("corners") or not cv2.isContourConvex(np.float32(plate["corners"])):
                continue
            counts["eligible"] += 1
            if (
                row["sha256"] in hashes
                or text in numbers
                or hashlib.sha256(text.encode()).hexdigest() in hashes
            ):
                counts["blocked"] += 1
                continue
            candidates.append(row)
        rng = random.Random(f"{SEED}-{source}")
        rng.shuffle(candidates)
        for row in candidates:
            plate = row["plates"][0]
            text = plate["number"].strip().upper()
            if (
                row["sha256"] in hashes
                or text in numbers
                or hashlib.sha256(text.encode()).hexdigest() in hashes
            ):
                continue
            if counts["selected"] < per_source:
                counts["selected"] += 1
                chosen.append(row)
            elif special(plate):
                rare.append(row)
                counts["additional_rare"] += 1
            else:
                continue
            numbers.add(text)
            hashes.add(row["sha256"])
        audit[source] = dict(counts)
    random.Random(SEED).shuffle(chosen)
    for row in rare:
        row["extra"] = True
    if mode == "multi":
        return list(multiple_plates(root, hashes, numbers)), audit
    if mode == "static":
        return list(guide_samples(chosen + rare)), audit
    return chosen + rare, audit


def pixels(root, row):
    raw = ArchiveImage(root / "originals", row["source"], row["member"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError("Source image has changed")
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None or image.shape[:2] != (row["height"], row["width"]):
        raise ValueError("Image dimension mismatch")
    return cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)


def score(arm, points, count, corners, area, expected, mode):
    if len(points) != count * 9:
        raise ValueError("Malformed native result")
    for start in range(0, count * 9, 9):
        number = points[start]
        if arm == "ocr":
            return True, number == expected
        quad = np.float32(points[start + 1 : start + 9]).reshape(4, 2)
        overlap, _ = cv2.intersectConvexConvex(quad, corners)
        if 2 * overlap >= area + cv2.contourArea(quad) - overlap:
            return True, number == expected
        if mode != "multi":
            return True, False
    return False, False


def replay(proc, image, plate, mode):
    corners = np.float32(plate["corners"])
    area = cv2.contourArea(corners)
    height, width = image.shape[:2]
    proc.stdin.write(struct.pack("<iii", width, height, int(bool(plate["double_row"]))))
    proc.stdin.write(corners.tobytes())
    proc.stdin.write(memoryview(image))
    proc.stdin.flush()
    scores, used = {}, []
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Native replay failed ({proc.poll()})")
        if line == b"\n":
            break
        arm, ms, count, *points = line.decode().rstrip("\n").split("\t")
        if arm == "full":
            used = [key for key in points.pop().split(",") if key]
        returned, ok = score(arm, points, int(count), corners, area, plate["number"].strip().upper(), mode)
        scores[arm] = {"ms": float(ms), "returned": int(returned), "ok": ok}
    expected = (
        {"full", "frames2", "frames4", "hdScan", "policeLive"}
        if mode == "static"
        else {"base", "full", "ocr", *ARMS}
    )
    if set(scores) != expected:
        raise ValueError("Native replay arms do not match the requested mode")
    return {"scores": scores, "used": used}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=settings().root)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--per-source", type=int, default=96)
    parser.add_argument("--mode", choices=("photo", "multi", "static"), default="photo")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.per_source < 1:
        parser.error("--per-source must be positive")
    args.out = args.out or HERE / "build" / args.mode
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    m = args.models
    files = [
        m / name
        for name in (
            "pose26.onnx",
            "recog_spatial_attention.onnx",
            "recog_cnn_ctc.onnx",
            "recog_cnn_ctc_ref.onnx",
        )
    ]
    model_ids = {f.name: file_sha256(f) for f in files}
    rows, audit = select(args.root, args.per_source, args.mode)
    if not rows:
        raise ValueError("No independent samples")
    frozen = "\n".join(row["sha256"] for row in rows)
    manifest = dict(
        seed=SEED,
        files=model_ids,
        split=audit,
        mode=args.mode,
        count=len(rows),
        rules=file_sha256(Path(rules.__file__)),
        arms=ARMS if args.mode != "static" else ("hdScan", "policeLive", "frames2", "frames4"),
        set_sha256=hashlib.sha256(frozen.encode()).hexdigest(),
    )
    print(json.dumps(manifest), flush=True)
    (args.out / "protocol.json").write_text(json.dumps(manifest, indent=2))
    (args.out / "sample.txt").write_text(frozen)
    cmd = [HERE / "build" / "replay_cpu", *files[:2], args.mode]
    with (
        subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc,
        (args.out / "scores.jsonl").open("x") as stream,
    ):
        for i, row in enumerate(rows):
            image = pixels(args.root, row)
            plate = row.get("target", row["plates"][0])
            if i < 2:
                replay(proc, image, plate, args.mode)
            result = replay(proc, image, plate, args.mode)
            result.update(
                source=row["source"],
                subset=row["subset"],
                extra=row.get("extra", False),
                sha256=row["sha256"],
                police=plate["number"].endswith("警"),
                region_o=plate["number"][1:2] == "O",
                double=bool(plate["double_row"]),
            )
            print(json.dumps(result), file=stream, flush=True)
            if (i + 1) % 16 == 0:
                print(i + 1, "/", len(rows), flush=True)
        proc.stdin.close()
        if proc.wait() or any(file_sha256(f) != model_ids[f.name] for f in files):
            raise RuntimeError("Incomplete run or changed model")
    print("Completed", len(rows), flush=True)


if __name__ == "__main__":
    main()
