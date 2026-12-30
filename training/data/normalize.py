"""Publish one set of scene annotations and a compact OCR view. No image copies."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from training import file_sha256
from training.data.library import ARCHIVES, official_index, periods
from training.data.library.__main__ import fingerprint, save
from training.data.library.mixed import convert
from training.data.manifest import REF_SCHEMA, check_plate, manifest_rows, plate_ref, write_line
from training.data.paths import settings

REAL = ("ccpd2019", "ccpd2020", "crpd")


def plate_digest(plates):
    return hashlib.sha256(json.dumps(plates, sort_keys=True).encode()).digest()


def review_inputs(root, output, release, corrections):
    """Validate corrections against the pinned bytes and preserve every source record."""
    changes, reserved = {}, set()
    # Compare against the published projection, including edits reverted to official labels.
    published = {
        (scene["source"], scene["image"]): plate_digest(scene["plates"])
        for split in ("train", "val", "test")
        for scene in manifest_rows(root / "manifests/detection" / split, split)
    }
    coverage = json.loads((corrections / "coverage.json").read_bytes()) if corrections else {}
    for key in ARCHIVES:
        folder = root / "datasets" / key
        public = official_index(root, key)
        original = release["benchmarks"][key]["index_sha256"]
        if file_sha256(public) != original:
            raise ValueError(f"Wrong official index: {key}")
        path = folder / "index.jsonl"
        if key in REAL and corrections:
            path = corrections / key / "index.jsonl"
            entry = coverage[f"{key}/index.jsonl"]
            if entry["original_sha256"] != original or file_sha256(path) != entry["corrected_sha256"]:
                raise ValueError(f"Wrong correction version: {key}")
        target = output / "datasets" / key
        target.mkdir(parents=True)
        tags = periods(folder)
        found = set()
        plate_counts = Counter()
        with public.open() as a, path.open() as b, (target / "index.jsonl").open("w") as out:
            for old, row in zip(map(json.loads, a), map(json.loads, b), strict=True):
                for field in ("member", "sha256", "source", "origin_split", "subset", "width", "height"):
                    if old[field] != row[field] or row["source"] != key:
                        raise ValueError(f"Different source identity: {key}")
                if old["origin_split"] in ("test", "val", "holdout") or old["subset"] in ("weather", "np"):
                    for rec in (old, row):
                        reserved.update(p["number"] for p in rec["plates"] if p["number"])
                if old["origin_split"] == "test" and row["sha256"] in tags:
                    found.add(row["sha256"])
                identity = key, row["member"]
                previous = published.pop(identity, None)
                if previous is not None and previous != plate_digest(row["plates"]):
                    changes[identity] = row
                plate_counts[row["origin_split"]] += len(row["plates"])
                write_line(out, row)
        if found != set(tags):
            raise ValueError(f"Time labels outside public test: {key}")
        if key == "cblprd":
            if file_sha256(target / "index.jsonl") != original:
                raise ValueError("Unexpected changes to synthetic data")
            continue
        info = json.loads((folder / "dataset.json").read_bytes())
        info.update(
            index_sha256=file_sha256(target / "index.jsonl"),
            plates=dict(plate_counts),
            official_sha256=original,
        )
        release["datasets"][key].update(info)
        save(target / "dataset.json", info)
        if public.name != "official.jsonl":
            (target / "official.jsonl").hardlink_to(public)
        if corrections:
            shutil.copyfile(corrections / key / "flags.jsonl", target / "flags.jsonl")
    if published:
        raise ValueError("Unknown source member in published scenes")
    return changes, reserved


def project(root, output, release, changes, reserved):
    """Keep the existing split membership. On conflicts test wins over val, then train."""
    counts, ignored = Counter(), Counter()
    roles, hashes = {}, set()
    times = {k: periods(root / "datasets" / k) for k in REAL}
    with (output / "excluded.jsonl").open("w") as log:
        excluded = root / "metadata/correction_exclusions.jsonl"
        if excluded.exists():
            with excluded.open() as rows:
                for item in map(json.loads, rows):
                    ignored[item["reason"]] += 1
                    write_line(log, item)
        for split in ("test", "val", "train"):
            with ExitStack() as stack:

                def writer(task):
                    p = output / "manifests" / task / split / "labels.jsonl"
                    p.parent.mkdir(parents=True)
                    return stack.enter_context(p.open("x"))

                det, ocr = writer("detection"), writer("recognition")
                scenes = manifest_rows(root / "manifests/detection" / split, split)
                crops = manifest_rows(root / "manifests/recognition" / split, split)
                for scene in scenes:
                    key = scene["source"]
                    ids = []
                    for i, plate in enumerate(scene["plates"]):
                        row = next(crops)
                        if (row["scene_sha256"], row["plate_index"], row["source"], row["plates"]) != (
                            scene["sha256"],
                            i,
                            key,
                            [dict(plate, corners=None)],
                        ):
                            raise ValueError(f"Broken source linkage: {scene['image']}")
                        ids.append(row["sha256"])
                    updated = changes.get((key, scene["image"]))
                    if updated:
                        if updated["sha256"] != scene["sha256"]:
                            raise ValueError("Mismatched corrected image")
                        if [p["corners"] for p in scene["plates"]] != [
                            p["corners"] for p in updated["plates"]
                        ]:
                            _, _, _, corrected = convert((split, updated, root / "originals"))
                            ids = [row["sha256"] for row, _ in corrected]
                        scene["plates"] = updated["plates"]
                    for plate in scene["plates"]:
                        check_plate(plate, scene["width"], scene["height"])
                    numbers = {p["number"] for p in scene["plates"]}
                    reason = None
                    if split == "train" and not numbers.isdisjoint(reserved):
                        reason = "holdout"
                    elif any(roles.get(n, split) != split for n in numbers):
                        reason = "split"
                    elif not hashes.isdisjoint(ids) or len(set(ids)) != len(ids):
                        reason = "duplicate"
                    if reason:
                        ignored[reason] += 1
                        write_line(log, dict(source=key, image=scene["image"], split=split, reason=reason))
                        continue
                    if len(ids) != len(scene["plates"]):
                        raise ValueError("Missing OCR identities")
                    hashes.update(ids)
                    roles.update(dict.fromkeys(numbers, split))
                    if split == "test":
                        scene["time_of_day"] = times[key].get(scene["sha256"], "unknown")
                    write_line(det, scene)
                    counts[f"detector/{split}/{key}"] += 1
                    for i, digest in enumerate(ids):
                        write_line(ocr, plate_ref(scene, i, digest))
                        counts[f"recognition/{split}/{key}"] += 1
                if next(crops, None) is not None:
                    raise ValueError("Unlinked OCR rows")
            print(
                split, sum(v for k, v in counts.items() if k.startswith(f"recognition/{split}/")), flush=True
            )
    release["mixed"]["counts"] = counts
    release["mixed"]["correction_exclusions"] = ignored
    print("excluded", ignored, flush=True)
    for name, task, schema in (
        ("detection", "detector", "plate/v1"),
        ("recognition", "recognition", REF_SCHEMA),
    ):
        path = output / "manifests" / name
        stats = {s: fingerprint(path / s / "labels.jsonl") for s in ("train", "val", "test")}
        release["tasks"][task] = stats
        save(path / "metadata/dataset.json", dict(task=task, schema=schema, splits=stats))
    save(output / "metadata/mixed.json", release["mixed"])
    save(output / "metadata/release.json", release)


def prepare(root, out, corrections):
    release = json.loads((root / "metadata/release.json").read_bytes())
    changes, reserved = review_inputs(root, out, release, corrections)
    custom = Path("custom/scene/test/labels.jsonl")
    custom_file = root / "datasets" / custom
    if corrections and custom_file.exists():
        entry = json.loads((corrections / "coverage.json").read_bytes())[str(custom)]
        if (
            file_sha256(custom_file) != entry["original_sha256"]
            or file_sha256(corrections / custom) != entry["corrected_sha256"]
        ):
            raise ValueError("custom has changed")
        dest = out / "datasets" / custom
        dest.parent.mkdir(parents=True)
        shutil.copyfile(corrections / custom, dest)
        custom_file = dest
    if custom_file.exists():
        with custom_file.open() as rows:
            for row in map(json.loads, rows):
                if row["split"] != "test":
                    raise ValueError("custom is test only")
                reserved.update(p["number"] for p in row["plates"] if p["number"])
    project(root, out, release, changes, reserved)
    (out / "excluded.jsonl").rename(out / "metadata/correction_exclusions.jsonl")
    for split in ("train", "val", "test"):
        n = sum(1 for _ in manifest_rows(out / "manifests/recognition" / split, split))
        if n != release["tasks"]["recognition"][split]["plates"]:
            raise ValueError(f"Count mismatch: {split}")


def publish(root, out, backup):
    if backup.is_relative_to(root):
        raise ValueError("Choose a backup outside the active library")
    backup.mkdir(parents=True, exist_ok=False)
    done = []
    try:
        for f in sorted(out.rglob("*"), key=lambda p: p.name == "release.json"):
            if not f.is_file():
                continue
            rel = f.relative_to(out)
            path = root / rel
            old = backup / rel
            if path.is_symlink() or path.resolve() != path:
                raise ValueError(f"Indirect destination: {path}")
            if path.exists():
                old.parent.mkdir(parents=True, exist_ok=True)
                old.hardlink_to(path)
            f.replace(path)
            done.append((path, old))
    except BaseException:
        for path, old in reversed(done):
            if old.exists():
                old.replace(path)
            else:
                path.unlink()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corrections", type=Path, help="Import the former reviewed indexes once")
    parser.add_argument(
        "--backup", type=Path, help="Publish with this new rollback directory. Omit for dry run."
    )
    args = parser.parse_args()
    root = settings().root
    with TemporaryDirectory(dir=root) as tmp:
        prepare(root, Path(tmp), args.corrections)
        if args.backup:
            publish(root, Path(tmp), args.backup.resolve())
