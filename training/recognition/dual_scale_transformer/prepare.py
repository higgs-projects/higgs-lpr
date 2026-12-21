"""Prepare reproducible, train-only sampling inputs for teacher ablations."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from training import file_sha256
from training.cli import positive_int
from training.data.cblprd import TYPES
from training.data.library import ARCHIVES
from training.data.manifest import check_plate
from training.data.paths import settings

from .data import training_sets
from .evaluate import load_run
from .focus import Focus, rivals


@torch.inference_mode()
def mine(model, data, batch, device, seed):
    """Look for near misses after one seeded augmentation of every training plate."""
    other = np.empty_like(data.labels)
    margins = np.empty_like(data.labels, dtype=np.float32)
    order = np.arange(len(data))
    rng = np.random.default_rng(seed)
    for step, (ids, small, large) in enumerate(
        data.batches(batch, device, rng, order=order, difficult=True), 1
    ):
        scores = model(small, large).characters.cpu().numpy()
        other[ids], margins[ids] = rivals(scores, data.labels[ids])
        if step % 250 == 0:
            print("Mining", int(ids[-1]) + 1, "/", len(data), flush=True)
    focus = Focus(data.labels, other, margins)
    return (focus.contrast > 0).any(1), focus.summary


def supplement(root, per_type, seed):
    """Exclude all real records and all synthetic holdouts by content and number."""
    release = json.loads((root / "metadata/release.json").read_bytes())
    blocked, hashes = set(), set()
    indices = {}
    for key in ARCHIVES:
        index = root / "datasets" / key / "index.jsonl"
        indices[key] = file_sha256(index)
        if indices[key] != release["benchmarks"][key]["index_sha256"]:
            raise ValueError(f"Changed source index: {key}")
        with index.open() as stream:
            for row in map(json.loads, stream):
                if key == "cblprd" and row["origin_split"] == "train":
                    continue
                hashes.add(row["sha256"])
                blocked.update(p["number"] for p in row["plates"] if p["number"])
    for split in ("train", "val", "test"):
        with (root / "manifests/recognition" / split / "labels.jsonl").open() as stream:
            hashes.update(row["sha256"] for row in map(json.loads, stream))
    with (root / "datasets/cblprd/index.jsonl").open() as stream:
        candidates = list(enumerate(stream))
    rng = np.random.default_rng(seed)
    rng.shuffle(candidates)
    # Store only source row IDs, never a second copy of the images.
    chosen, counts = [], Counter()
    for i, line in candidates:
        row = json.loads(line)
        if row["origin_split"] != "train" or row.get("issues"):
            continue
        (p,) = row["plates"]
        kind = p["plate_type"]
        if kind not in TYPES or (per_type is not None and counts[kind] >= per_type):
            continue
        if row["sha256"] in hashes or p["number"] in blocked:
            continue
        check_plate(p, row["width"], row["height"], crop=True)
        chosen.append(i)
        hashes.add(row["sha256"])
        blocked.add(p["number"])
        counts[kind] += 1
        if per_type is not None and len(chosen) == per_type * len(TYPES):
            break
    if not chosen or (per_type is not None and len(chosen) != per_type * len(TYPES)):
        raise ValueError(f"Insufficient disjoint synthetic labels: {counts}")
    return sorted(chosen), dict(counts=counts, indices=indices, per_type=per_type)


def prepare(paths, parent, output, device, batch, per_type, seed):
    output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    train, val = training_sets(paths.tasks["detector"])
    data = dict(train=train.signature, val=val.signature)
    model, origin = load_run(parent, device, data)
    hard, summary = mine(model, train, batch, device, seed)
    print(summary, flush=True)
    synthetic, extra = supplement(paths.root, per_type, seed)
    path = output / "sampling.npz"
    np.savez_compressed(path, hard=hard, synthetic=synthetic)
    meta = dict(
        parent=origin["checkpoint"],
        data=data,
        seed=seed,
        device=device,
        focus=summary,
        synthetic=extra,
        sha256=file_sha256(path),
    )
    (output / "sampling.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(extra, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    p.add_argument("--batch", type=positive_int, default=64)
    amount = p.add_mutually_exclusive_group()
    amount.add_argument("--per-type", type=positive_int, default=6144)
    amount.add_argument("--all-synthetic", action="store_true", help="use every disjoint training crop")
    p.add_argument("--seed", type=int, default=842)
    args = p.parse_args()
    prepare(
        settings(root=args.root),
        args.parent,
        args.output,
        args.device,
        args.batch,
        None if args.all_synthetic else args.per_type,
        args.seed,
    )
