"""Read local OCR data directly from datasets/custom. Never change published task splits."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from training import file_sha256

from .manifest import (
    SCHEMA,
    SUFFIXES,
    canonical_number,
    inspect,
    load,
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


def crops(folder, split="test"):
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


def reserve(root, reserved, color_roots, *, crpd_crops=None):
    """Read all holdouts before taking any training samples."""
    if root is not None and not root.is_dir():
        raise ValueError(f"Missing custom directory: {root}")
    blocked, seen = reserved
    color_ids = set()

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
        return color_ids

    for _, row in loose(root, "test"):
        protect(row)
    for path in manifests(root):
        if path.name == "index.jsonl":
            for _, row in indexed_rows(path):
                if row["split"] == "test":
                    protect(row)
        elif path.parent.name == "test":
            for _, row in records(path.parent.parent, "test"):
                protect(row)
    return color_ids


def periods(root):
    path = root / "scene/test/time_of_day.jsonl"
    values = {}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for row in map(json.loads, f):
                key = row["sha256"]
                if key in values or row["time_of_day"] not in ("day", "night", "unknown"):
                    raise ValueError(f"Invalid or duplicate time_of_day in {path}")
                values[key] = row["time_of_day"]
    return values


def test_catalog(root, *, ocr_role=None, model=None):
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

    from .custom_history import audit

    labels = periods(root)
    unique = {}
    diagnostic_numbers = set()
    duplicates = 0
    for path, item in items():
        # A study-specific overlap is evidence for that study only. Keep manual exclusions.
        if item.get("ocr_role") == "diagnostic" and not item.get("overlap", {}).get("study"):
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
        period = item.get("time_of_day", "unknown")
        if period not in ("day", "night", "unknown"):
            raise ValueError(f"Invalid time_of_day for {path}")
        extra = labels.get(row["sha256"], "unknown")
        if extra != "unknown" and period not in ("unknown", extra):
            raise ValueError(f"Conflicting time_of_day for {path}")
        if period != "unknown" or extra != "unknown":
            row["time_of_day"] = extra if period == "unknown" else period
        previous = unique.setdefault(row["sha256"], row)
        if previous is not row:
            if "time_of_day" in row:
                if previous.setdefault("time_of_day", row["time_of_day"]) != row["time_of_day"]:
                    raise ValueError(f"Conflicting time_of_day for {path}")
            if previous["plates"] != row["plates"] or previous["kind"] != row["kind"]:
                raise ValueError(f"Conflicting custom test labels for {path}")
            duplicates += 1
    rows = sorted(unique.values(), key=lambda r: r["image"])
    if labels.keys() - unique.keys():
        raise ValueError("Unknown image in custom time_of_day annotations")
    decisions, history = audit(root, rows, model, diagnostic_numbers)
    roles = Counter(decisions.values())
    roles["negative"] = len(rows) - len(decisions)
    if ocr_role:
        allowed = {"test"} if ocr_role == "test" else {"diagnostic", "unverified"}
        rows = [r for r in rows if decisions.get(r["sha256"]) in allowed]
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode())
    protocol = dict(
        source="custom",
        origin_split=ocr_role or "test",
        ocr_roles=roles,
        history=history,
        time_of_day=Counter(r.get("time_of_day", "unknown") for r in rows if r["plates"]),
        images=len(rows),
        duplicates=duplicates,
        plates=sum(len(row["plates"]) for row in rows),
        groups=Counter(row["subset"] for row in rows),
        kinds=Counter(row["kind"] for row in rows),
        index_sha256=digest.hexdigest(),
    )
    return protocol, rows
