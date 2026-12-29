"""Check the paired experiment's historical data and cache identities."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from training.artifacts import read, verify
from training.sampling import sampler
from training.sampling.quality import encode_groups


def rebuild(args, previous):
    data = args.tasks["recognition"]
    with TemporaryDirectory() as folder:
        info = sampler.prepare(args, data, Path(folder), [1])
    baseline = read(previous / "run.json")
    if info["synthetic"] or any(
        value != (baseline["sampling"][key][:1] if key == "epochs" else baseline["sampling"][key])
        for key, value in info.items()
    ):
        raise ValueError("Mixed pool, seed or recipe changed since the frozen-head study")
    return info


def index_data(cache, previous):
    """Use exactly the old CNN pool, including the split that was dev only for SpatialAttention."""
    n = previous["sampling"]["real"]
    verify(cache / "index.npz", read(cache / "split.json")["index_sha256"])
    verify(cache / "quality.npz", read(cache / "cache.json")["hashes"]["quality.npz"])
    with np.load(cache / "index.npz", allow_pickle=False) as d:
        split, numbers, sources = d["split"], d["numbers"], d["sources"]
    if (
        not np.isin(split[:n], ("train", "dev")).all()
        or not (split[n:] == "val").all()
        or Counter(sources[:n]) != Counter(previous["sampling"]["sources"])
        or set(numbers[:n]).intersection(numbers[n:])
    ):
        raise ValueError("Mixed-01 training and validation splits changed")
    with np.load(cache / "quality.npz", allow_pickle=False) as d:
        quality = encode_groups(d)[:n]
    return numbers, sources[:n], quality
