"""Portable JSONL manifests for scenes and isolated recognition crops."""
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from training import ALPHABET, COLORS

from .library.storage import ArchiveImage
from .paths import SPLITS, split_dir

SCHEMA = "plate/v1"
SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def number_id(number):
    return hashlib.sha256(number.encode("utf-8")).hexdigest()


def canonical_number(value):
    if not isinstance(value, str):
        raise ValueError("Expected a plate number")
    number = value.strip().upper()
    if len(number) not in (7, 8) or not set(number) <= set(ALPHABET[1:]):
        raise ValueError("Expected 7 or 8 characters in the mobile vocabulary")
    return number


def record(image, sha, width, height, plates, *, split, source, kind="scene"):
    """The content digest is both file identifier and integrity check."""
    return dict(schema=SCHEMA, split=split, kind=kind, source=source, image=Path(image).as_posix(),
                sha256=sha, width=width, height=height, plates=plates)


def write_line(out, value):
    print(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False), file=out)


def records(data, split):
    folder = split_dir(data, split).resolve()
    path = folder / "labels.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Check the dataset path with uv run -m training paths.")
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            try:
                item = json.loads(line)
                if not isinstance(item, dict) or not isinstance(item["plates"], list):
                    raise ValueError("Expected a record with a plates array")
                name = Path(item["image"])
                if "storage" in item and item["storage"] != "originals":
                    raise ValueError("Unknown image storage")
                if item.get("storage") == "originals":
                    image = ArchiveImage.from_manifest(folder, item)
                else:
                    image = (folder / name).resolve()
                    if name.is_absolute() or not image.is_relative_to(folder) or image.suffix.lower() not in SUFFIXES:
                        raise ValueError("Expected a relative JPG, PNG or BMP inside the split")
                if "schema" in item:
                    if (item["schema"] != SCHEMA or item["split"] != split or item["kind"] not in ("scene", "crop", "color")
                            or not isinstance(item["source"], str) or not item["source"]
                            or not isinstance(item["sha256"], str)
                            or type(item["width"]) is not int or type(item["height"]) is not int):
                        raise ValueError("Invalid plate/v1 metadata or split")
                elif item.get("kind", "scene") != "scene":
                    raise ValueError("Crop records require plate/v1 metadata")
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{split} row {i}: {exc}") from exc
            yield image, item


def rows(data, split):
    """Only annotated scenes (including explicit negatives) are detection examples."""
    for path, item in records(data, split):
        if item.get("kind", "scene") == "scene":
            yield path, item["plates"]


def load(path):
    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    if isinstance(path, ArchiveImage):
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), flags)
    else:
        image = cv2.imread(str(path), flags)
    if image is None:
        raise ValueError("Unreadable image")
    return image


def check_plate(plate, w, h, *, crop=False, color_only=False):
    if color_only:
        if not crop or plate["number"] is not None or plate["color"] not in COLORS:
            raise ValueError("Colour supervision requires a labelled crop without a number")
        group = plate.get("number_sha256")
        if group is not None and not re.fullmatch("[0-9a-f]{64}", group):
            raise ValueError("Invalid colour grouping digest")
    elif canonical_number(plate["number"]) != plate["number"]:
        raise ValueError("Use uppercase plate numbers without surrounding whitespace")
    if plate.get("color") is not None and plate["color"] not in COLORS:
        raise ValueError("Unrecognized colour")
    if crop:
        if plate.get("corners") is not None or (plate.get("double_row") is not None and type(plate["double_row"]) is not bool):
            raise ValueError("A crop does not supply a detection quadrilateral")
        return
    if type(plate["double_row"]) is not bool:
        raise ValueError("double_row must be a boolean")
    check_corners(plate["corners"], w, h)


def check_corners(corners, w, h):
    q = np.asarray(corners, dtype=np.float32)
    if q.shape != (4, 2) or not np.isfinite(q).all() or (q < 0).any() or (q >= [w, h]).any():
        raise ValueError("Expected four in-frame corners")
    edges = np.roll(q, -1, axis=0) - q
    dx, dy = edges.T
    if (dx*np.roll(dy, -1) - dy*np.roll(dx, -1) <= 4).any():
        raise ValueError("Expected convex TL, TR, BR, BL corners")
    if q[:2, 1].mean() >= q[2:, 1].mean() or q[[0, 3], 0].mean() >= q[[1, 2], 0].mean():
        raise ValueError("Corner order must start at top left")


def inspect(path, item):
    raw = path.read_bytes()
    key = hashlib.sha256(raw)
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None or min(image.shape[:2]) < 10:
        raise ValueError("Invalid or unreadable image")
    h, w = image.shape[:2]
    if "schema" in item and (item["width"], item["height"], item["sha256"]) != (w, h, key.hexdigest()):
        raise ValueError("Image content or size differs from metadata")
    crop = item.get("kind") in ("crop", "color")
    if crop and len(item["plates"]) != 1:
        raise ValueError("Expected exactly one plate per crop")
    for plate in item["plates"]:
        check_plate(plate, w, h, crop=crop, color_only=item.get("kind") == "color")
    return key.digest()


def _inspections(data, split, color_only, workers):
    def verify(pair):
        i, (path, item) = pair
        if (item.get("kind") == "color") != color_only:
            raise ValueError(f"{split} row {i}: use colour-only data as a separate supplement")
        try:
            return item, inspect(path, item)
        except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
            raise ValueError(f"{split} row {i}: {exc}") from exc

    entries = enumerate(records(data, split), 1)
    if workers == 1:
        yield from map(verify, entries)
    else:
        with ThreadPoolExecutor(workers) as pool:
            for batch in batched(entries, 128):
                yield from pool.map(verify, batch)


def audit(data, *, splits=SPLITS, color_only=False, workers=1):
    """Retain legacy fingerprints for existing scene-only datasets and runs."""
    seen_numbers, seen_images, summary = {}, {}, {}
    for split in splits:
        manifest = split_dir(data, split) / "labels.jsonl"
        if not manifest.is_file():
            raise FileNotFoundError(f"Missing {manifest}. Check the dataset path with uv run -m training paths.")
        with manifest.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256")
        images = count = crop_count = 0
        classes = dict.fromkeys(COLORS, 0)
        for item, key in _inspections(data, split, color_only, workers):
            images += 1
            if key in seen_images:
                raise ValueError(f"Duplicate image in {seen_images[key]}/{split}, row {images}")
            seen_images[key] = split
            digest.update(key)
            crop_count += item.get("kind") in ("crop", "color")
            for plate in item["plates"]:
                count += 1
                if color_only:
                    classes[plate["color"]] += 1
                number = plate.get("number_sha256") if color_only else plate["number"]
                if number is None:
                    continue
                prev = seen_numbers.setdefault(number, split)
                if prev != split:
                    raise ValueError(f"Plate ID leaks across {prev}/{split}, row {images}")
        if not count:
            raise ValueError(f"{split}: at least one annotated plate required")
        summary[split] = {"images": images, "plates": count, "sha256": digest.hexdigest()}
        if crop_count:
            summary[split].update(crops=crop_count, scenes=images-crop_count)
        if color_only:
            summary[split]["colors"] = classes
    return summary


class PlateSample(NamedTuple):
    path: Path | ArchiveImage
    corners: list | None
    number: str
    color: int

    def read(self, size):
        from training.inference import rectify

        image = load(self.path)
        if self.corners is not None:
            return rectify(image, self.corners, size)
        return cv2.resize(image, size) if image.shape[:2] != size[::-1] else image


def samples(data, split, *, selection=None):
    """Keep only references and labels in memory. Load the pixels when a batch needs them."""
    index = 0
    for path, item in records(data, split):
        if item.get("kind") == "color":
            raise ValueError("Colour-only crops cannot supervise plate numbers")
        for plate in item["plates"]:
            if selection is None or index in selection:
                color = COLORS.index(plate["color"]) if plate.get("color") else -1
                corners = None if item.get("kind") == "crop" else plate["corners"]
                yield PlateSample(path, corners, plate["number"], color)
            index += 1


def crops(data, split, *, selection=None):
    for sample in samples(data, split, selection=selection):
        yield sample.read((160, 64)), sample.number, sample.color
