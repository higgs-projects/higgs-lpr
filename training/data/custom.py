"""Read local OCR data directly from datasets/custom. Never change published task splits."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from training import COLORS, PROVINCES, file_sha256

from .library import ARCHIVES
from .manifest import (
    LEGACY_CROP_SIZE,
    SCHEMA,
    SUFFIXES,
    PlateSample,
    canonical_number,
    inspect,
    load,
    number_id,
    record,
    records,
)


def indexed_rows(index):
    """The historical release uses one index for all splits and annotation types."""
    directories = {"crop": "number", "scene": "scene", "color": "color"}
    with index.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            split = row["origin_split"]
            path = Path(row["image"])
            if (
                split not in ("train", "val", "test")
                or path.parts[:2] != (directories.get(row["kind"]), split)
                or ".." in path.parts
            ):
                raise ValueError("Invalid custom index path or split")
            yield index.parent / path, dict(row, split=split)


def crops(folder, split="train"):
    """Drop-in single-plate crops use NUMBER.ext or NUMBER_view.ext."""
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in SUFFIXES or path.name.startswith("."):
            continue
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Invalid custom image: {path}")
        try:
            number = canonical_number(path.stem.partition("_")[0])
        except ValueError as exc:
            raise ValueError(f"Use NUMBER.ext or NUMBER_view.ext for custom crops: {path}") from exc
        h, w = load(path).shape[:2]
        plate = dict(number=number, corners=None, color=None, double_row=None)
        yield (
            path,
            record(
                path.relative_to(folder),
                file_sha256(path),
                w,
                h,
                [plate],
                split=split,
                source="custom",
                kind="crop",
            ),
        )


def loose(root, split):
    """A split manifest takes precedence over file names."""
    folder = root / split
    if not (folder / "labels.jsonl").exists():
        yield from crops(folder, split)


def folders_for(root):
    """Legacy single-source directories and complete, atomic Mac imports."""
    reserved_names = {"train", "val", "test", "color", "metadata", "batches"}
    folders = [root] + sorted(p for p in root.iterdir() if p.is_dir() and p.name not in reserved_names)
    batches = root / "batches"
    if batches.is_dir():
        for batch in sorted(batches.iterdir()):
            if batch.is_dir() and not batch.name.startswith("."):
                folders.extend(
                    p for p in sorted(batch.iterdir()) if p.is_dir() and not p.name.startswith(".")
                )
    for folder in folders:
        if folder.resolve() != folder:
            raise ValueError("Indirect custom dataset directory")
    return folders


def manifests(root):
    for folder in folders_for(root):
        for split in ("val", "test", "train"):
            path = folder / split / "labels.jsonl"
            if path.is_file():
                if path.resolve() != path:
                    raise ValueError("Indirect custom labels")
                yield path
    for name in ("color/val/labels.jsonl", "index.jsonl"):
        path = root / name
        if path.is_file():
            if path.resolve() != path:
                raise ValueError("Indirect custom manifest")
            yield path


def sources(root, reserved, color_roots, *, crpd_crops=None):
    """Read all holdouts before taking any training samples."""
    if root is not None and not root.is_dir():
        raise ValueError(f"Missing custom directory: {root}")
    blocked, seen = reserved
    color_ids, files = set(), {}

    def protect(row):
        seen.add(row["sha256"])
        if "scene_sha256" in row:
            seen.add(row["scene_sha256"])
        for plate in row["plates"]:
            if plate.get("number"):
                blocked.add(canonical_number(plate["number"]))
            if plate.get("number_sha256"):
                color_ids.add(plate["number_sha256"])

    if crpd_crops and crpd_crops.is_dir():
        for split in ("val", "test"):
            for _, row in records(crpd_crops, split):
                protect(row)
    for folder in set(color_roots) - {None}:
        if (folder / "val/labels.jsonl").is_file():
            for _, row in records(folder, "val"):
                protect(row)
    if root is None:
        return [], color_ids, files

    folders = folders_for(root)
    for split in ("val", "test"):
        for _, row in loose(root, split):
            protect(row)
    for path in manifests(root):
        if path.name == "index.jsonl":
            for _, row in indexed_rows(path):
                if row["split"] != "train":
                    protect(row)
        elif path.parent.name != "train":
            for _, row in records(path.parent.parent, path.parent.name):
                protect(row)
        if path != root / "color/val/labels.jsonl":
            files[path.relative_to(root).as_posix()] = file_sha256(path)
    return folders, color_ids, files


def candidates(root, folders):
    if folders:
        yield from loose(root, "train")
    for folder in folders:
        if (folder / "train/labels.jsonl").is_file():
            yield from records(folder, "train")
    index = root / "index.jsonl"
    if index.is_file():
        for path, row in indexed_rows(index):
            if row["split"] == "train" and row["kind"] != "color" and row["plates"]:
                yield path, row


def collect(root, reserved, folders, color_ids, files, rectification, *, images=None):
    """Choose a single picture per new number, in stable source order."""
    blocked, seen = reserved
    selected, rejected = {}, Counter()
    for path, row in candidates(root, folders):
        if any(
            row.get(key, "").lower().split("_")[0] in (*ARCHIVES, "clpr", "glpd")
            for key in ("source", "origin_source")
        ):
            raise ValueError(f"Public dataset mislabeled as custom: {path}")
        if (
            row.get("schema") != SCHEMA
            or row["split"] != "train"
            or row.get("origin_split", "train") != "train"
            or row["kind"] not in ("crop", "scene")
            or len(row["plates"]) != 1
            or "storage" in row
            or "scene_sha256" in row
            or "plate_index" in row
            or path.suffix.lower() not in SUFFIXES
            or not path.is_relative_to(root)
            or path.resolve() != path
        ):
            raise ValueError(f"Expected a local crop or single-plate scene in custom/train: {path}")
        number = canonical_number(row["plates"][0]["number"])
        if number[0] not in PROVINCES:
            rejected["other_prefix"] += 1
        elif number in blocked or number_id(number) in color_ids or row["sha256"] in seen:
            rejected["reserved"] += 1
        elif number in selected:
            rejected["same_number"] += 1
        else:
            selected[number] = path, row

    pool, digest = [], hashlib.sha256()
    origins, kinds, prefixes, colors = Counter(), Counter(), Counter(), Counter()
    for number, (path, row) in selected.items():
        if row["sha256"] in seen:
            raise ValueError("Conflicting numbers for the same custom image")
        original = (images or root) / path.relative_to(root)
        if original.resolve() != original or not original.is_relative_to(images or root):
            raise ValueError("Indirect custom image")
        inspect(original, row)
        blocked.add(number)
        seen.add(row["sha256"])
        plate = row["plates"][0]
        color = COLORS.index(plate["color"]) if plate.get("color") else -1
        pool.append(
            PlateSample(
                original,
                plate.get("corners"),
                number,
                color,
                row["sha256"],
                LEGACY_CROP_SIZE if rectification == "crop" else None,
                plate.get("double_row"),
            )
        )
        digest.update(json.dumps([path.relative_to(root).as_posix(), row], sort_keys=True).encode())
        origins[row.get("origin_source", row["source"])] += 1
        kinds[row["kind"]] += 1
        prefixes[number[0]] += 1
        colors[plate.get("color") or "unknown"] += 1
    if any(file_sha256(root / name) != sha for name, sha in files.items()):
        raise ValueError("Custom input changed during sampling")
    return pool, dict(
        images=len(pool),
        origins=origins,
        kinds=kinds,
        prefixes=prefixes,
        colors=colors,
        excluded=rejected,
        sha256=digest.hexdigest(),
        inputs=files,
    )


def test_catalog(root, *, ocr_role=None):
    """Validate all holdouts. OCR scoring selects either independent or diagnostic positives."""
    if ocr_role not in (None, "test", "diagnostic"):
        raise ValueError("Unknown custom OCR role")
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"Missing custom directory: {root}")

    def items():
        yield from loose(root, "test")
        for labels in manifests(root):
            if labels.parent.name == "test" and labels.name == "labels.jsonl":
                for path, item in records(labels.parent.parent, "test"):
                    role = item.get("ocr_role", "test")
                    if (
                        item.get("schema") != SCHEMA
                        or "storage" in item
                        or labels.parent / item["image"] != path
                        or role not in ("test", "diagnostic")
                        or (
                            role == "test"
                            and (item.get("origin_split", "test") != "test" or "overlap" in item)
                        )
                        or item["kind"] not in ("scene", "crop")
                    ):
                        raise ValueError(f"Expected a labelled local test image in {labels}")
                    inspect(path, item)
                    yield path, item

    unique = {}
    diagnostic_numbers = set()
    duplicates = 0
    for path, item in items():
        if item.get("ocr_role") == "diagnostic":
            diagnostic_numbers.update(p["number"] for p in item["plates"])
        row = dict(
            image=path.relative_to(root).as_posix(),
            sha256=item["sha256"],
            width=item["width"],
            height=item["height"],
            plates=item["plates"],
            kind=item["kind"],
            source="custom",
            origin_split="test",
            subset=item.get("origin_source", item["source"]),
        )
        if item.get("time_of_day") in ("day", "night"):
            row["time_of_day"] = item["time_of_day"]
        previous = unique.setdefault(row["sha256"], row)
        if previous is not row:
            if "time_of_day" in row:
                if previous.setdefault("time_of_day", row["time_of_day"]) != row["time_of_day"]:
                    raise ValueError(f"Conflicting time_of_day for {path}")
            if previous["plates"] != row["plates"] or previous["kind"] != row["kind"]:
                raise ValueError(f"Conflicting custom test labels for {path}")
            duplicates += 1
    rows = sorted(unique.values(), key=lambda r: r["image"])
    roles = Counter()
    for row in rows:
        if not row["plates"]:
            role = "negative"
        elif any(p["number"] in diagnostic_numbers for p in row["plates"]):
            role = "diagnostic"
        else:
            role = "test"
        roles[role] += 1
        if role != "test":
            row["ocr_role"] = role
    if ocr_role:
        rows = [r for r in rows if r.get("ocr_role", "test") == ocr_role]
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode())
    protocol = dict(
        source="custom",
        origin_split=ocr_role or "test",
        ocr_roles=roles,
        images=len(rows),
        duplicates=duplicates,
        plates=sum(len(row["plates"]) for row in rows),
        groups=Counter(row["subset"] for row in rows),
        kinds=Counter(row["kind"] for row in rows),
        index_sha256=digest.hexdigest(),
    )
    return protocol, rows
