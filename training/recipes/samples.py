"""Use the same real and supplemental training examples for all single-scale recognizers."""

import json
import random
from collections import defaultdict

from training.data.manifest import records, samples
from training.recipes.sampling import check_pool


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
    if args.recipe:
        check_pool(run, args.data)
        sources = args.recipe["dataset"].get("sources")
    yield from samples(
        args.data,
        "train",
        selection=selection,
        sources=sources,
        scenes=args.scenes,
        rectification=args.rectification,
    )
    yield from getattr(args, "_source_samples", ())
    if hasattr(args, "glpd"):
        from training.data import glpd

        yield from glpd.samples(args.library_root / "originals", run / "glpd.jsonl")
    if args.cblprd:
        from training.data import cblprd

        yield from cblprd.samples(args.cblprd, run / "cblprd.jsonl")
