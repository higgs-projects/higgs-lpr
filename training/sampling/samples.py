"""Use the same real and supplemental training examples for all single-scale recognizers."""

import json
import random
from collections import defaultdict

import numpy as np

from training import file_sha256
from training.data.manifest import records, samples
from training.sampling.sampler import check_pool


def select_prefixes(data, cap, seed, selection=None):
    pools = defaultdict(list)
    index = 0
    for _, row in records(data, "train"):
        for plate in row["plates"]:
            if selection is None or index in selection:
                pools[plate["number"][0]].append(index)
            index += 1
    rng = random.Random(seed)
    selected = set()
    for ids in pools.values():
        selected.update(rng.sample(ids, cap) if len(ids) > cap else ids)
    return selected, {k: min(cap, len(v)) for k, v in pools.items()}


def training_samples(args, run):
    selection = getattr(args, "_main_selection", None)
    if args.recognition_prefix_cap:
        selection, counts = select_prefixes(args.data, args.recognition_prefix_cap, args.seed, selection)
        (run / "prefix-counts.json").write_text(json.dumps(counts, ensure_ascii=False, indent=2) + "\n")
    sources = None
    supplement = None
    if args.recipe:
        supplement = check_pool(run, args.data)
        sources = args.recipe["dataset"].get("sources")
    yield from samples(
        args.data,
        "train",
        selection=selection,
        sources=sources,
        scenes=args.scenes,
        rectification=args.rectification,
    )
    if supplement:
        folder = args.library_root / "datasets/openits"
        if file_sha256(folder / "train/labels.jsonl") != supplement["sha256"]:
            raise ValueError("OpenITS manifest changed after sampling")
        excluded = set(supplement["excluded"])
        for i, sample in enumerate(samples(folder, "train")):
            if i not in excluded:
                yield sample
    if args.cblprd:
        from training.data import cblprd

        yield from cblprd.samples(args.cblprd, run / "cblprd.jsonl")


def splice_province(first, second, length):
    """Keep the first glyph of A and the remaining glyphs of B, with a two-pixel seam."""
    width = first.shape[1]
    split = max(14, min(width - 24, round(width / length * 1.15)))
    result = second.copy()
    result[:, :split] = first[:, :split]
    for x, weight in ((split - 1, 0.65), (split, 0.35)):
        result[:, x] = first[:, x] * weight + second[:, x] * (1 - weight)
    return result


def read_batch(data, indices, size, pool):
    """Read a slice of the saved order. A paired row changes both the pixels and target."""
    rows = np.asarray(indices)
    ids = rows if rows.ndim == 1 else rows[:, 0]

    def read(row):
        index, partner = (row, -1) if rows.ndim == 1 else row
        item = data[index]
        image, number = item.read(size), item.number
        if partner >= 0:
            other = data[partner]
            image = splice_province(image, other.read(size), len(number))
            number = number[0] + other.number[1:]
        return image, number

    images, numbers = zip(*pool.map(read, rows))
    return np.stack(images), list(numbers), ids
