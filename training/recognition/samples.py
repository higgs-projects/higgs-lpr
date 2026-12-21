"""Use the same real and supplemental training examples for both mobile recognizers."""

import json
import random
from collections import defaultdict

from training.data.manifest import records, samples


def select_prefixes(data, cap, seed):
    pools = defaultdict(list)
    index = 0
    for _, row in records(data, "train"):
        for plate in row["plates"]:
            pools[plate["number"][0]].append(index)
            index += 1
    rng = random.Random(seed)
    selected = set()
    for ids in pools.values():
        selected.update(rng.sample(ids, cap) if len(ids) > cap else ids)
    return selected, {k: min(cap, len(v)) for k, v in pools.items()}


def training_samples(args, run):
    selection = None
    if args.recognition_prefix_cap:
        selection, counts = select_prefixes(args.data, args.recognition_prefix_cap, args.seed)
        (run / "prefix-counts.json").write_text(json.dumps(counts, ensure_ascii=False, indent=2) + "\n")
    yield from samples(args.data, "train", selection=selection)
    if args.cblprd:
        from training.data import cblprd

        yield from cblprd.samples(args.cblprd, run / "cblprd.jsonl")


def training_crops(args, run):
    for sample in training_samples(args, run):
        yield sample.read((160, 64)), sample.number, sample.color
