"""Portable JSONL manifests for scenes and isolated recognition crops."""

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from itertools import batched, chain
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from training import ALPHABET, COLORS, file_sha256

from .library.storage import SUPPLEMENTS, ArchiveImage, crop_input
from .paths import SPLITS, scene_folders, split_dir

SCHEMA = "plate/v1"
LEGACY_CROP_SIZE = (160, 64)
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
    return dict(
        schema=SCHEMA,
        split=split,
        kind=kind,
        source=source,
        image=Path(image).as_posix(),
        sha256=sha,
        width=width,
        height=height,
        plates=plates,
    )


def write_line(out, value):
    print(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False),
        file=out,
    )


REF_SCHEMA = "plate/ref-v1"


def plate_ref(scene, index, digest):
    return dict(schema=REF_SCHEMA, scene_sha256=scene["sha256"], plate_index=index, sha256=digest)


def annotated_plates(scenes):
    for scene in scenes:
        for idx in range(len(scene["plates"])):
            yield scene, idx


def expand_ref(ref, scene, idx):
    """Reconstruct a legacy-compatible view without storing a second set of labels."""
    digest = ref["sha256"]
    if (
        type(ref["plate_index"]) is not int
        or ref != plate_ref(scene, idx, digest)
        or not re.fullmatch("[0-9a-f]{64}", digest)
    ):
        raise ValueError("OCR reference does not match the next scene plate")
    plate = dict(scene["plates"][idx], corners=None)
    row = record(
        f"images/rectified/{digest[:2]}/{digest}.png",
        digest,
        *LEGACY_CROP_SIZE,
        [plate],
        split=scene["split"],
        source=scene["source"],
        kind="crop",
    )
    row.update(scene_sha256=scene["sha256"], plate_index=idx)
    for key in ("subset", "origin_split", "time_of_day"):
        if key in scene:
            row[key] = scene[key]
    return row


def manifest_rows(folder, split):
    """Stream paired files in lockstep. Original standalone plate/v1 files remain valid."""
    path = folder / "labels.jsonl"
    parents = None
    with path.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            try:
                item = json.loads(line)
                if isinstance(item, dict) and item.get("schema") == REF_SCHEMA:
                    if i == 1 and folder.parent.name == "recognition":
                        source = folder.parent.parent / "detection" / split / "labels.jsonl"
                        with source.open(encoding="utf-8") as scenes:
                            parents = annotated_plates(map(json.loads, scenes))
                            for ref in chain([item], map(json.loads, stream)):
                                scene, idx = next(parents, (None, None))
                                if scene is None or scene["split"] != split or scene["kind"] != "scene":
                                    raise ValueError("Missing or invalid OCR parent")
                                yield expand_ref(ref, scene, idx)
                            if next(parents, None) is not None:
                                raise ValueError("Incomplete OCR index")
                        return
                    raise ValueError("Unexpected OCR reference")
                yield item
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{path}: {exc}") from exc


def subset_key(row):
    group = row.get("subset")
    if not group and row.get("plates"):
        group = row["plates"][0].get("plate_type")
    return f"{row.get('source', 'local')}/{group or 'default'}"


def records(data, split):
    folder = split_dir(data, split).resolve()
    path = folder / "labels.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Check the dataset path with uv run -m training paths.")
    for i, item in enumerate(manifest_rows(folder, split), 1):
        try:
            if not isinstance(item, dict) or not isinstance(item["plates"], list):
                raise ValueError("Expected a record with a plates array")
            if split in ("train", "val") and item.get("source") == "custom":
                raise ValueError("custom is test-only")
            name = Path(item["image"])
            if "storage" in item and item["storage"] != "originals":
                raise ValueError("Unknown image storage")
            if item.get("storage") == "originals":
                image = ArchiveImage.from_manifest(folder, item)
            else:
                image = (folder / name).resolve()
                if (
                    name.is_absolute()
                    or not image.is_relative_to(folder)
                    or image.suffix.lower() not in SUFFIXES
                ):
                    raise ValueError("Expected a relative JPG, PNG or BMP inside the split")
                source = item.get("source")
                if source in SUPPLEMENTS and "archive" in item and not image.exists():
                    if folder.parent.name != source or folder.parent.parent.name != "datasets":
                        raise ValueError("Expected a source-specific supplement directory")
                    ref = ArchiveImage(
                        folder.parents[2] / "originals", source, item["member"],
                        item["sha256"], split, item["archive"],
                    )
                    if ref.local_path() != image:
                        raise ValueError("Unexpected supplement image path")
                    image = ref
            if "schema" in item:
                if (
                    item["schema"] != SCHEMA
                    or item["split"] != split
                    or item["kind"] not in ("scene", "crop", "color")
                    or not isinstance(item["source"], str)
                    or not item["source"]
                    or not isinstance(item["sha256"], str)
                    or type(item["width"]) is not int
                    or type(item["height"]) is not int
                ):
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


def load(path, *, expected_sha256=None):
    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    if isinstance(path, (ArchiveImage, bytes)) or expected_sha256 is not None:
        raw = path if isinstance(path, bytes) else path.read_bytes()
        if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise ValueError("Scene changed since publication")
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), flags)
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
        if plate.get("corners") is not None or (
            plate.get("double_row") is not None and type(plate["double_row"]) is not bool
        ):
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
    if (dx * np.roll(dy, -1) - dy * np.roll(dx, -1) <= 4).any():
        raise ValueError("Expected convex TL, TR, BR, BL corners")
    if q[:2, 1].mean() >= q[2:, 1].mean() or q[[0, 3], 0].mean() >= q[[1, 2], 0].mean():
        raise ValueError("Corner order must start at top left")


def inspect(path, item):
    if (
        isinstance(path, Path)
        and len(path.parents) >= 4
        and item.get("source") == "cblprd"
        and item.get("sha256")
        and not path.exists()
    ):
        path = crop_input(path.parents[3], path, item["split"], item["sha256"])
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


def _inspections(data, split, color_only, workers, parents):
    def verify(pair):
        i, (path, item) = pair
        if (item.get("kind") == "color") != color_only:
            raise ValueError(f"{split} row {i}: use colour-only data as a separate supplement")
        try:
            if parents and linked_crop(item):
                # The PNG digest identifies the sample in the published split. The actual
                # training pixels come from the parent, validated on every decode.
                parents.resolve(item)
                check_plate(item["plates"][0], item["width"], item["height"], crop=True)
                if not re.fullmatch("[0-9a-f]{64}", item["sha256"]):
                    raise ValueError("Invalid crop digest")
                return item, bytes.fromhex(item["sha256"])
            return item, inspect(path, item)
        except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
            raise ValueError(f"{split} row {i}: {exc}") from exc

    entries = enumerate(records(data, split), 1)
    if workers == 1 or parents:
        yield from map(verify, entries)
    else:
        with ThreadPoolExecutor(workers) as pool:
            for batch in batched(entries, 128):
                yield from pool.map(verify, batch)


def audit(
    data, *, splits=SPLITS, color_only=False, workers=1, scenes=None, verify_scenes=True, published=True
):
    """Retain legacy fingerprints for existing scene-only datasets and runs."""
    seen_numbers, seen_images, summary = {}, {}, {}
    for split in splits:
        manifest = split_dir(data, split) / "labels.jsonl"
        if not manifest.is_file():
            raise FileNotFoundError(
                f"Missing {manifest}. Check the dataset path with uv run -m training paths."
            )
        with manifest.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256")
        images = count = crop_count = 0
        classes = dict.fromkeys(COLORS, 0)
        parents = None
        if scenes is not None or manifest.parent.parent.name == "recognition":
            source = scenes if scenes is not None else scene_folders(data)
            parents = SceneIndex(source, split, verify_images=verify_scenes, published=published)
        for item, key in _inspections(data, split, color_only, workers, parents):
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
            summary[split].update(crops=crop_count, scenes=images - crop_count)
        if color_only:
            summary[split]["colors"] = classes
    return summary


class PlateSample(NamedTuple):
    path: Path | ArchiveImage | bytes
    corners: list | None
    number: str
    color: int
    scene_sha256: str | None = None
    crop_size: tuple[int, int] | None = None
    double_row: bool | None = None

    def read(self, size):
        from training.inference import rectify

        image = load(self.path, expected_sha256=self.scene_sha256)
        if self.corners is not None:
            image = rectify(image, self.corners, self.crop_size or size)
        return cv2.resize(image, size) if image.shape[:2] != size[::-1] else image


def rectification_metadata(scenes, size, *, mode=None):
    """Pin the extra source of geometry without changing the published recognition split IDs."""
    if mode is None:
        mode = "scene" if scenes is not None else "crop"
    if mode not in ("scene", "crop"):
        raise ValueError(f"Unknown rectification mode: {mode}")
    manifests = {}
    if scenes is not None:
        for split in SPLITS:
            path = split_dir(scenes, split) / "labels.jsonl"
            if path.is_file():
                manifests[split] = file_sha256(path)
    return dict(mode=mode, size=list(size), scene_manifests=manifests)


def linked_crop(row):
    return "scene_sha256" in row or "plate_index" in row


class SceneIndex:
    """Join a split by content and plate ordinal. Never depend on scene or crop row order."""

    def __init__(self, scenes, split, *, verify_images=False, published=True):
        self.scenes = scenes
        self.split = split
        self.verify_images = verify_images
        self.published = published
        self.parents = None

    def _index(self):
        parents = {}
        folder = split_dir(self.scenes, self.split)
        published = folder.parent / "metadata/dataset.json"
        for path, scene in records(self.scenes, self.split):
            sha = scene["sha256"]
            if scene["kind"] != "scene" or sha in parents or not re.fullmatch("[0-9a-f]{64}", sha):
                raise ValueError(f"Expected distinct scenes in {self.split}")
            if self.verify_images:
                inspect(path, scene)
            parents[sha] = (path, scene["source"], scene["width"], scene["height"], scene["plates"])
        if self.published and published.is_file():
            # Include the four corners as well as ordered scene hashes, as in audit().
            with (folder / "labels.jsonl").open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256")
            for sha in parents:
                digest.update(bytes.fromhex(sha))
            meta = json.loads(published.read_bytes())
            if meta["task"] != "detector" or meta["splits"][self.split]["sha256"] != digest.hexdigest():
                raise ValueError(f"Scene annotations changed since publication: {self.split}")
        return parents

    def resolve(self, row, *, rectification="scene"):
        if self.parents is None:
            self.parents = self._index()
        sha, index = row.get("scene_sha256"), row.get("plate_index")
        if not isinstance(sha, str) or sha not in self.parents:
            raise ValueError(f"Missing parent scene in {self.split}: {sha}")
        path, source, width, height, plates = self.parents[sha]
        if type(index) is not int or not 0 <= index < len(plates):
            raise ValueError(f"Invalid plate_index for scene {sha}")
        plate = plates[index]
        if (
            row["kind"] != "crop"
            or row["split"] != self.split
            or row["source"] != source
            or len(row["plates"]) != 1
            or plate["number"] != row["plates"][0]["number"]
        ):
            raise ValueError(f"Recognition label and parent scene do not match: {sha}/{index}")
        check_corners(plate["corners"], width, height)
        color = row["plates"][0].get("color")
        return PlateSample(
            path,
            plate["corners"],
            plate["number"],
            COLORS.index(color) if color else -1,
            sha,
            LEGACY_CROP_SIZE if rectification == "crop" else None,
            plate.get("double_row"),
        )


def samples(
    data, split, *, with_metadata=False, selection=None, sources=None, scenes=None, rectification="scene"
):
    """Keep only references and labels in memory. Load the pixels when a batch needs them."""
    index = 0
    if scenes is None:
        scenes = scene_folders(data)
    parents = SceneIndex(scenes, split)
    for path, item in records(data, split):
        if sources is not None and item.get("source", "standalone") not in sources:
            continue
        if item.get("kind") == "color":
            raise ValueError("Colour-only crops cannot supervise plate numbers")
        for plate in item["plates"]:
            if selection is None or index in selection:
                if linked_crop(item):
                    sample = parents.resolve(item, rectification=rectification)
                else:
                    color = COLORS.index(plate["color"]) if plate.get("color") else -1
                    corners = None if item.get("kind") == "crop" else plate["corners"]
                    sample = PlateSample(
                        path, corners, plate["number"], color, double_row=plate.get("double_row")
                    )
                yield (sample, item) if with_metadata else sample
            index += 1


def crops(data, split, *, selection=None, scenes=None, size=LEGACY_CROP_SIZE, rectification="scene"):
    for sample in samples(data, split, selection=selection, scenes=scenes, rectification=rectification):
        yield sample.read(size), sample.number, sample.color
