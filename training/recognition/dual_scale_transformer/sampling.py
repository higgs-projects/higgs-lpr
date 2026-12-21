"""Matched-budget teacher training. Real plates are never dropped by rebalancing."""

import hashlib
import json
from collections import Counter

import numpy as np

from training import ALPHABET, COLORS, file_sha256
from training.data.library.storage import ArchiveImage

from ..labels import targets

MIXES = ("mix16", "mix40", "full", "camera", "restore")
RECIPES = ("control", "balance", "hard", "synthetic", "rows", "joint", *MIXES)


def mix_indices(indices, recipe, total, seed):
    """Nested training-only pools. Keep the same class distribution in expectation."""
    sizes = {"mix16": round(total * 21 / 128), "mix40": round(total * 0.4)}
    count = sizes.get(recipe, len(indices))
    if not 0 < count <= len(indices):
        raise ValueError("Not enough disjoint synthetic plates for this ratio")
    return np.sort(np.random.default_rng(seed).permutation(indices)[:count])


def append_crops(data, root, indices, digest):
    index = root / "datasets/cblprd/index.jsonl"
    if file_sha256(index) != digest:
        raise ValueError("Synthetic index changed")
    selected = set(indices.tolist())
    numbers, colors = [], []
    with index.open() as stream:
        for i, line in enumerate(stream):
            if i not in selected:
                continue
            row = json.loads(line)
            if row["source"] != "cblprd" or row["origin_split"] != "train" or row.get("issues"):
                raise ValueError("Expected a CBLPRD training crop")
            (plate,) = row["plates"]
            numbers.append(plate["number"])
            data.double_rows.append(plate["plate_type"] in ("双层黄牌", "拖拉机绿牌"))
            colors.append(COLORS.index(plate["color"]))
            path = ArchiveImage(root / "originals", "cblprd", row["member"])
            data.examples.append((path, row["sha256"], None))
    if len(set(numbers)) != len(indices) or data.numbers.intersection(numbers):
        raise ValueError("Missing or repeated synthetic training IDs")
    data.labels = np.concatenate((data.labels, targets(numbers).numpy()))
    data.colors = np.concatenate((data.colors, colors))
    data.numbers.update(numbers)


def draw(first, hard, total, recipe, seed):
    real = len(hard)
    if total < len(first) or real > len(first):
        raise ValueError("The sampling budget must cover all unique plates")
    counts = np.bincount(first[:real])
    prob = np.ones(real)
    if recipe != "control":
        # Bound the replication of classes with only a handful of observations.
        prob = np.maximum(1000, counts[first[:real]]) ** -0.75
    if recipe not in ("control", "balance"):
        prob *= 1 + 4 * hard
    rng = np.random.default_rng(seed)
    repeats = rng.choice(real, total - len(first), p=prob / prob.sum())
    order = np.concatenate((np.arange(len(first)), repeats))
    rng.shuffle(order)
    real_order = order[order < real]
    summary = dict(
        draws=len(order),
        real_draws=len(real_order),
        synthetic_draws=len(order) - len(real_order),
        hard_draws=int(hard[real_order].sum()),
        prefixes=dict(Counter(ALPHABET[i] for i in first[order])),
        order_sha256=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest(),
    )
    return order, summary


def sampling(data, root, folder, parent, signatures, recipe, total, seed):
    if recipe not in RECIPES:
        raise ValueError("Unknown sampling recipe")
    meta = json.loads((folder / "sampling.json").read_bytes())
    path = folder / "sampling.npz"
    if meta["parent"] != parent or meta["data"] != signatures or file_sha256(path) != meta["sha256"]:
        raise ValueError("Sampling inputs do not match these weights and splits")
    with np.load(path, allow_pickle=False) as archive:
        hard = archive["hard"]
        if hard.dtype != bool or hard.shape != (len(data),):
            raise ValueError("Expected one difficulty flag per real training plate")
        if recipe in ("synthetic", "rows", "joint", *MIXES):
            selection = archive["synthetic"]
            if recipe in MIXES:
                if meta["synthetic"].get("per_type", 0) is not None:
                    raise ValueError("Mixture studies require --all-synthetic inputs")
                selection = mix_indices(selection, recipe, total, seed)
            append_crops(data, root, selection, meta["synthetic"]["indices"]["cblprd"])
    order, stats = draw(data.labels[:, 0], hard, total, recipe, seed)
    stats.update(recipe=recipe, sampling_sha256=file_sha256(folder / "sampling.json"))
    if recipe in MIXES:
        stats["selection_sha256"] = hashlib.sha256(selection.astype("<i8").tobytes()).hexdigest()
    return order, stats
