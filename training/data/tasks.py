"""Validate individual tasks and their shared plate identities and crop lineage."""

import json

from .manifest import SPLITS, audit, number_id, records
from .paths import scene_folders, task_name


def check_tasks(folders, *, published=True, scenes=None, verify_scenes=True):
    summaries, roles, images, parents, children = {}, {}, {}, {}, {}
    matched_colors, color_labels = {}, {}
    kinds = {"detector": "scene", "recognition": "crop", "color": "color"}
    if scenes is None and "recognition" in folders:
        scenes = scene_folders(folders["recognition"], folders.get("detector"))
    for task, folder in folders.items():
        splits = ("train", "val") if task == "color" else SPLITS
        summary = audit(
            folder,
            splits=splits,
            color_only=task == "color",
            workers=5,
            scenes=scenes if task == "recognition" else None,
            # A full detector audit already verifies every parent image and corner.
            verify_scenes=verify_scenes and "detector" not in folders,
            published=published,
        )
        if published:
            meta = json.loads((folder / "metadata/dataset.json").read_bytes())
            if task_name(meta["task"]) != task or meta["splits"] != summary:
                raise ValueError(f"{task} dataset changed since publication")
        summaries[task] = summary
        for split in splits:
            for _, row in records(folder, split):
                if row["kind"] != kinds[task]:
                    raise ValueError(f"Expected only {kinds[task]} images in {task}")
                sha = row["sha256"]
                if images.setdefault(sha, split) != split:
                    raise ValueError("Same image crosses task splits")
                for idx, plate in enumerate(row["plates"]):
                    key = number_id(plate["number"]) if plate["number"] else plate.get("number_sha256")
                    if key and roles.setdefault(key, split) != split:
                        raise ValueError("Same plate number crosses task splits")
                    if task == "detector":
                        parents[sha, idx] = (split, key)
                    if task == "color":
                        color_labels[sha] = (plate["color"], key)
                    if task == "recognition" and row.get("color_source") == "color":
                        matched_colors[sha] = (plate["color"], key)
                    if task == "recognition" and "scene_sha256" in row:
                        parent = (row["scene_sha256"], row["plate_index"])
                        if parent in children:
                            raise ValueError("Duplicate rectified plate")
                        children[parent] = (split, key)
    if "detector" in folders and "recognition" in folders and parents != children:
        raise ValueError("Rectified plate and parent scene do not match")
    if "color" in folders:
        for sha, (color, key) in matched_colors.items():
            label, linked_id = color_labels.get(sha, (None, None))
            if label != color or not color or linked_id not in (None, key):
                raise ValueError("Joined colour label differs from colour source")
    return summaries
