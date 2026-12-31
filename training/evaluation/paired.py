"""Paired FP32 inference. One ground-truth crop feeds both weights, no post-correction."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import cv2
import numpy as np
import torch

from training import COLORS, PROVINCES, file_sha256
from training.artifacts import read, write_json
from training.benchmark import load_image, official_rows
from training.data.custom import test_catalog
from training.data.library import official_index, periods
from training.data.paths import settings
from training.evaluation.scoring import targets
from training.inference import rectify
from training.recognition import CHECKPOINT_FILES, INITIAL_WEIGHTS, INPUTS
from training.recognition.clearlpr.net import ClearLPRReference
from training.recognition.cnn_ctc.net import CNNCTCReference
from training.recognition.images import model_inputs
from training.recognition.labels import truth
from training.recognition.layers import ctc
from training.recognition.networks import RECOGNITION_MODELS

PARTITIONS = ("custom", "ccpd2020", "crpd", "cblprd", "weather", "ccpd2019")


def dataset(paths, part):
    root = paths.root
    if part == "custom":
        if "custom" not in paths.tasks:
            raise ValueError("No custom test library configured. Select public sources with --partitions.")
        folder = paths.tasks["custom"]
        spec, rows = test_catalog(folder)
        return folder, spec, (r for r in rows if r["plates"]), {}
    source = "ccpd2019" if part == "weather" else part
    spec = json.loads((root / "benchmarks" / f"{source}.json").read_bytes())
    release = json.loads((root / "metadata/release.json").read_bytes())
    index = official_index(root, source)
    if release["benchmarks"][source] != spec or file_sha256(index) != spec["index_sha256"]:
        raise ValueError(f"Release mismatch: {source}")
    rows = official_rows(index, spec["origin_split"])
    if part == "weather":
        with index.open() as f:
            rows = [r for r in map(json.loads, f) if r["subset"] == "weather"]
        if not rows:
            raise ValueError("Missing CCPD2019 weather partition")
        spec = dict(
            spec,
            plates=sum(len(row["plates"]) for row in rows),
            images=len(rows),
            groups={"weather": len(rows)},
            origin_split="supplement",
        )
    return root, spec, rows, periods(index.parent)


def prepare(root, row, size):
    image = load_image(root, row["source"], row)
    _, valid = targets(row, image, details=True)
    by_index = {}
    for _, q, double, _, index in valid:
        crop = rectify(image, q, size) if q is not None else cv2.resize(image, size)
        by_index[index] = (crop, double)
    return by_index


def predict(model, key, crops, device):
    outputs = model(model_inputs(np.stack(crops), INPUTS[key], device))
    if isinstance(outputs, tuple):
        logits, color = outputs
        colors = [COLORS[j] for j in color.argmax(-1).tolist()]
    else:
        logits, colors = outputs, [None] * len(crops)
    ids = logits.argmax(-1).cpu().numpy()
    texts = [ctc.decode(row) for row in ids] if key == "cnn_ctc" else truth(ids).tolist()
    return list(zip(texts, colors, strict=True))


def paired(models, key, items, device):
    if not items:
        return []
    crops = [x for x, _ in items]
    original = predict(models[0], key, crops, device)
    trained = predict(models[1], key, crops, device)
    # The upstream 78-class CTC contract splits annotated double rows. Keep its
    # raw-crop result too so the model-only comparison has identical inputs.
    reference = original.copy()
    if key == "cnn_ctc":
        extra, positions = [], []
        for j, (x, double) in enumerate(items):
            if double:
                h, w = x.shape[:2]
                bottom = x[h // 3 :]
                top = cv2.resize(x[: 5 * h // 12], (w, len(bottom)))
                extra.append(cv2.resize(np.concatenate([top, bottom], axis=1), (w, h)))
                positions.append(j)
        if extra:
            for j, pred in zip(positions, predict(models[0], key, extra, device), strict=True):
                reference[j] = pred
    return list(zip(original, reference, trained, strict=True))


def add(groups, confusion, row, plate, time, result):
    number = plate.get("number") or ""
    prefix = number[:1] if number and number[0] in PROVINCES else ""
    color = plate.get("color") or "未知"
    scene = row["subset"]
    raw, ref, new = result if result else (("", None),) * 3
    values = dict(
        n=1,
        invalid=int(result is None),
        province=int(bool(prefix)),
        known=int(color in COLORS),
        raw=int(bool(number) and raw[0] == number),
    )
    for name, (txt, col) in (("ref", ref), ("new", new)):
        values[name] = int(bool(number) and number == txt)
        values[name + "_prefix"] = int(bool(prefix) and prefix == txt[:1])
        values[name + "_color"] = int(color in COLORS and color == col)
        if prefix:
            confusion[(scene, name, prefix, txt[:1] or "空")] += 1
    values["fixed"] = int(values["new"] and not values["ref"])
    values["hurt"] = int(values["ref"] and not values["new"])
    for key in (
        ("汇总", "全部"),
        ("场景", scene),
        ("光照", time),
        ("底色", color),
        ("省份", prefix or "其他"),
        ("省份×底色", f"{prefix or '其他'}/{color}"),
        ("场景×省份", f"{scene}/{prefix or '其他'}"),
        ("场景×底色", f"{scene}/{color}"),
    ):
        groups[key].update(values)


def percent(n, d):
    return round(n * 100 / d, 5) if d else ""


def table(groups, model, *, color_ready=True):
    for (axis, name), x in groups.items():
        n = x["n"]
        yield [
            axis,
            name,
            n,
            x["invalid"],
            percent(x["raw"], n),
            percent(x["ref"], n),
            percent(x["new"], n),
            percent(x["new"] - x["ref"], n),
            x["fixed"],
            x["hurt"],
            x["province"],
            percent(x["ref_prefix"], x["province"]),
            percent(x["new_prefix"], x["province"]),
            x["known"],
            percent(x["ref_color"], x["known"]) if model == "cnn_ctc" else "",
            percent(x["new_color"], x["known"]) if color_ready else "",
        ]


@torch.inference_mode()
def measure(part, inputs, models, key, device, pool, *, color_ready=True):
    root, spec, rows, times = inputs
    groups, confusion, counts = defaultdict(Counter), Counter(), Counter()
    size = INPUTS[key].size
    print("evaluating", part, spec["plates"], flush=True)
    for j, chunk in enumerate(batched(rows, 128)):
        batch = list(pool.map(lambda row: prepare(root, row, size), chunk))
        items = [item for by_index in batch for item in by_index.values()]
        preds = iter(paired(models, key, items, device))
        for row, data in zip(chunk, batch, strict=True):
            counts[row["subset"]] += 1
            time = times.get(row["sha256"], row.get("time_of_day", "unknown"))
            predictions = {k: next(preds) for k in data}
            for k, plate in enumerate(row["plates"]):
                add(groups, confusion, row, plate, time, predictions.get(k))
        if j % 32 == 0:
            print(part, groups["汇总", "全部"]["n"], "/", spec["plates"], flush=True)
    if groups["汇总", "全部"]["n"] != spec["plates"] or (part != "custom" and counts != spec["groups"]):
        raise ValueError(f"Missing samples in {part}")
    return dict(
        metrics=list(table(groups, key, color_ready=color_ready)),
        confusion=[[*k, v] for k, v in sorted(confusion.items())],
    )


def evaluate(run, paths, device, *, partitions=PARTITIONS, on_scored=None):
    """Compare a completed recognition checkpoint with its upstream weights."""
    meta = read(run / "run.json")
    key = meta["args"]["recognizer"]
    if key not in INITIAL_WEIGHTS:
        raise ValueError(f"No original plate recognizer for {key}")
    weight = run / "recognition" / CHECKPOINT_FILES[key]
    hashes = [file_sha256(path) for path in (INITIAL_WEIGHTS[key], weight)]
    if hashes[1] != meta.get("checkpoints", {}).get("recognition") or not (run / "models").is_dir():
        raise ValueError("Expected a completed run with an unchanged checkpoint")
    folder = run / "scores"
    folder.mkdir(exist_ok=True)
    ref = CNNCTCReference if key == "cnn_ctc" else ClearLPRReference
    color_ready = read(run / "models/interface.json").get("color_ready", True)
    trained = RECOGNITION_MODELS[key].restore(weight, device)
    models = ref.restore(INITIAL_WEIGHTS[key], device), trained if color_ready else trained.forward_text
    with ThreadPoolExecutor(4) as pool:
        for part in partitions:
            if part not in PARTITIONS:
                raise ValueError(f"Unknown partition: {part}")
            inputs = dataset(paths, part)
            spec = inputs[1]
            identity = dict(model=key, weights=hashes, index=spec["index_sha256"], split=spec["origin_split"])
            if part != "custom":
                source = "ccpd2019" if part == "weather" else part
                times = official_index(paths.root, source).parent / "time_of_day.jsonl"
                identity["periods"] = file_sha256(times) if times.is_file() else None
            path = folder / f"{part}.json"
            if path.exists():
                result = read(path)
                if any(result[k] != v for k, v in identity.items()):
                    raise ValueError(f"Changed weights or dataset for {part}")
            else:
                result = measure(part, inputs, models, key, device, pool, color_ready=color_ready)
                write_json(path, dict(**identity, **result))
            if on_scored:
                on_scored()
            print("scored", part, result["metrics"][0], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="path to a completed training directory")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--partitions", nargs="+", choices=PARTITIONS, default=PARTITIONS)
    args = parser.parse_args()
    evaluate(args.run, settings(args.config, root=args.root), args.device, partitions=args.partitions)
