"""Check local training exposure against complete upstream evaluation pools."""

import json
from collections import Counter
from pathlib import Path

from training import file_sha256

from ..manifest import manifest_rows
from ..paths import SPLITS, settings
from . import ARCHIVES, official_index


def historical_training(folder):
    images, numbers = set(), set()
    for task in ("number", "scene"):
        with (folder / task / "train.jsonl").open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                images.add(row["sha256"])
                numbers.update(p["number"] for p in row["plates"] if p["number"])
    return images, numbers


def held_out_rows(root, key, expected):
    path = official_index(root, key)
    protocol = json.loads((root / "benchmarks" / (key + ".json")).read_bytes())
    if protocol != expected or file_sha256(path) != protocol["index_sha256"]:
        raise ValueError(f"Different benchmark index: {key}")
    with path.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            if row["origin_split"] not in ("val", "test", "holdout") and row["subset"] not in (
                "weather",
                "np",
            ):
                continue
            yield row


def corrected_holdout(root, key):
    """Keep corrected identities out of training without inflating official totals."""
    path = root / "datasets" / key / "index.jsonl"
    if path == official_index(root, key):
        return
    info = json.loads((path.parent / "dataset.json").read_bytes())
    if file_sha256(path) != info["index_sha256"]:
        raise ValueError(f"Refresh corrected manifests before sampling: {key}")
    with path.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            if row["origin_split"] in ("val", "test", "holdout") or row["subset"] in ("weather", "np"):
                yield row


def audit(root: Path):
    published = json.loads((root / "metadata/release.json").read_bytes())
    reserved_images, reserved_numbers = set(), set()
    known_images, known_numbers = {}, {}
    results = {}
    history = root / "metadata/history"
    if (history / "scene").is_dir():
        old_images, old_numbers = historical_training(history)
        results["v1_1_train_overlap_with_benchmarks"] = {}
    for key in ARCHIVES:
        groups = Counter()
        matches, repeats = set(), set()
        protocol = published["benchmarks"][key]
        for row in held_out_rows(root, key, protocol):
            reserved_images.add(row["sha256"])
            reserved_numbers.update(p["number"] for p in row["plates"] if p["number"])
            if row["origin_split"] == protocol["origin_split"]:
                groups[row["subset"]] += 1
                if "v1_1_train_overlap_with_benchmarks" in results:
                    if row["sha256"] in old_images:
                        matches.add(row["sha256"])
                    repeats.update(p["number"] for p in row["plates"] if p["number"] in old_numbers)
        if "v1_1_train_overlap_with_benchmarks" in results:
            results["v1_1_train_overlap_with_benchmarks"][key] = dict(
                distinct_file_hashes=len(matches), distinct_numbers=len(repeats)
            )
        for row in corrected_holdout(root, key):
            reserved_images.add(row["sha256"])
            reserved_numbers.update(p["number"] for p in row["plates"] if p["number"])
        if groups != protocol["groups"]:
            raise ValueError("Benchmark size mismatch")
    for task in ("detection", "recognition"):
        results[task] = {}
        for split in SPLITS:
            folder = root / "manifests" / task / split
            images = plates = overlap = 0
            numbers = set()
            prefixes = Counter()
            for row in manifest_rows(folder, split):
                images += 1
                if row["split"] != split or known_images.setdefault(row["sha256"], split) != split:
                    raise ValueError("Project split or image conflict")
                for plate in row["plates"]:
                    n = plate["number"]
                    if known_numbers.setdefault(n, split) != split:
                        raise ValueError("Cross-split number")
                    numbers.add(n)
                    prefixes[n[0]] += 1
                    plates += 1
                if split == "train":
                    overlap += int(
                        row["sha256"] in reserved_images or row.get("scene_sha256") in reserved_images
                    )
            if overlap or (split == "train" and not reserved_numbers.isdisjoint(numbers)):
                raise ValueError("Published training data conflicts with upstream holdout")
            results[task][split] = dict(
                images=images, plates=plates, distinct_numbers=len(numbers), prefixes=prefixes
            )
    results["training_overlap"] = {"held_out_file_hashes": 0, "held_out_known_numbers": 0}
    return results


if __name__ == "__main__":
    print(json.dumps(audit(settings().root), indent=2, ensure_ascii=False))
