"""Fixed quality validation on real crops. Never fit a threshold on validation rows."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import batched, chain

import numpy as np

from training import file_sha256
from training.artifacts import write_json
from training.data.manifest import number_id, records, samples

from . import cohort, sampler
from .quality import SIZE, characteristics, encode_groups, quality_groups
from .samples import training_samples


def quality_slices(features, sources, train):
    masks, limits = quality_groups(features, sources, train)
    codes = encode_groups(masks)
    # Additional diagnostics do not change the four flags used by the shared scene sampler.
    for name, col, q in (
        ("medium_detail", 1, 0.5),
        ("bright", 0, 0.8),
        ("clipped", 5, 0.9),
        ("low_contrast", 4, 0.2),
        ("tilted", 6, 0.8),
        ("perspective", 7, 0.8),
    ):
        limits[name] = {}
        values = features[:, col]
        flag = np.zeros(len(train), bool)
        for source in np.unique(sources[train]):
            valid = (sources == source) & np.isfinite(values)
            reference = values[train & valid]
            if len(reference):
                limit = float(np.quantile(reference, q))
                limits[name][str(source)] = limit
                flag |= valid & ((values > limit) if q > 0.5 else (values <= limit))
        masks[name] = flag
    masks["medium_detail"] &= ~masks["low_detail"]
    masks["clear"] = ~(masks["low_detail"] | masks["medium_detail"])
    return codes, masks, limits


def decode(sample):
    bgr = sample.read(SIZE)
    return bgr[:, :, ::-1], characteristics(bgr, sample.corners, extended=True)


def build(args, folder):
    """Write train, dev and validation in that order with one immutable row mapping."""
    args.data = args.tasks["recognition"]
    info = sampler.prepare(args, args.data, folder, [1])
    if info["synthetic"] or "custom" in info["sources"]:
        raise ValueError("Only public real training data allowed")
    write_json(folder / "run.json", {"sampling": info})
    digest = file_sha256(folder / "run.json")
    cohort.build_index(args, folder, info, digest, protect_validation=True)
    with np.load(folder / "index.npz") as index:
        split, numbers, sources = (index[k] for k in ("split", "numbers", "sources"))
    order = np.concatenate([np.flatnonzero(split == k) for k in ("train", "dev", "val")])
    offsets = np.full(len(split), -1)
    offsets[order] = np.arange(len(order))
    stream = chain(
        training_samples(args, folder),
        samples(args.data, "val", scenes=args.scenes, rectification=args.rectification),
    )
    protected = set()
    rgb = np.lib.format.open_memmap(
        folder / "rgb.npy", mode="w+", dtype="uint8", shape=(len(order), *SIZE[::-1], 3)
    )
    colors = np.empty(len(order), dtype="int64")
    features = np.empty((len(order), 8), dtype="float32")

    def aligned():
        for i, sample in zip(range(len(split)), stream, strict=True):
            if numbers[i] != sample.number:
                raise ValueError(f"Row mismatch {i}")
            if split[i] != "train":
                protected.add(number_id(sample.number))
                if sample.scene_sha256:
                    protected.add(sample.scene_sha256)
            if offsets[i] >= 0:
                yield offsets[i], sample

    seen = 0
    with ThreadPoolExecutor(max_workers=5) as threads:
        for batch in batched(aligned(), 256):
            ids, items = zip(*batch, strict=True)
            for j, item, (im, values) in zip(ids, items, threads.map(decode, items), strict=True):
                rgb[j], features[j], colors[j] = im, values, item.color
            seen += len(batch)
            if seen % 8192 == 0:
                print("Prepared", seen, "/", len(order), flush=True)
    if seen != len(order):
        raise ValueError("Missing images")
    rgb.flush()
    del rgb
    for _, row in records(args.color, "train"):
        if row["sha256"] in protected or row["plates"][0].get("number_sha256") in protected:
            args._color_excluded.add(row["sha256"])
    split, numbers, sources = split[order], numbers[order], sources[order]
    codes, masks, limits = quality_slices(features, sources, split == "train")
    np.savez(
        folder / "rows.npz",
        original=order,
        colors=colors,
        numbers=numbers,
        sources=sources,
        split=split,
        quality=codes,
    )
    dev = split == "dev"
    np.savez(folder / "dev.npz", **{k: v[dev] for k, v in masks.items()})
    report = dict(
        train=int(sum(split == "train")),
        dev=int(dev.sum()),
        val=int(sum(split == "val")),
        sources=Counter(sources[split == "train"].tolist()),
        dev_sources=Counter(sources[dev].tolist()),
        dev_prefix=Counter(n[0] for n in numbers[dev].tolist()),
        slices={k: int(v[dev].sum()) for k, v in masks.items()},
        thresholds=limits,
        isolation=info["isolation"],
        color_excluded=sorted(args._color_excluded),
    )
    report["hashes"] = {p.name: file_sha256(p) for p in folder.iterdir() if p.is_file()}
    write_json(folder / "seal.json", report)
    print("Split", report["train"], report["dev"], report["val"], report["slices"], flush=True)
