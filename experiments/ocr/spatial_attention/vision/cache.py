"""Cache rectified RGB pixels, never frozen backbone activations."""

from concurrent.futures import ThreadPoolExecutor
from itertools import batched, chain
from math import dist

import cv2
import numpy as np

from training import file_sha256
from training.artifacts import write_json
from training.data.manifest import samples
from training.recipes.cohort import quality_groups, rebuild
from training.recognition import INPUTS

SIZE = INPUTS["spatial_attention"].size


def pixels(sample):
    bgr = sample.read(SIZE)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_32F).var()
    # A relative loss of vertical edges is a proxy for horizontal smear.
    dx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0)).mean()
    dy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1)).mean()
    width = np.nan
    if sample.corners is not None:
        a, b, c, d = sample.corners
        width = (dist(a, b) + dist(d, c)) / 2
    return bgr[:, :, ::-1], (gray.mean(), sharpness, dx / (dy + 1), width)


def build_cache(args, root, previous, index):
    rebuild(args, previous)
    data = args.tasks["recognition"]
    main = samples(
        data,
        "train",
        selection=getattr(args, "_main_selection", None),
        sources=args.recipe["dataset"]["sources"],
        scenes=args.scenes,
        rectification=args.rectification,
    )
    val = samples(data, "val", scenes=args.scenes, rectification=args.rectification)
    stream = chain(main, args._source_samples, val)
    count = len(index["numbers"])
    path = root / "rgb.npy"
    temp = path.with_suffix(".tmp")
    cache = np.lib.format.open_memmap(temp, mode="w+", dtype=np.uint8, shape=(count, *SIZE[::-1], 3))
    features = np.full((count, 4), np.nan, dtype=np.float32)

    def eligible():
        for i, sample in zip(range(count), stream, strict=True):
            if sample.number != index["numbers"][i]:
                raise ValueError(f"Unmatched image at {i}")
            if index["split"][i] != "excluded":
                yield i, sample

    seen = 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        for batch in batched(eligible(), 128):
            ids, items = zip(*batch)
            for i, (rgb, values) in zip(ids, pool.map(pixels, items), strict=True):
                cache[i], features[i] = rgb, values
            seen += len(batch)
            if seen % 8192 == 0:
                print("RGB", seen, flush=True)
    cache.flush()
    del cache
    temp.replace(path)
    groups, limits = quality_groups(features, index["sources"], index["split"] == "train")
    np.savez(root / "quality.npz", **groups)
    counts = {
        part: {name: int(mask[index["split"] == part].sum()) for name, mask in groups.items()}
        for part in ("train", "dev", "val")
    }
    write_json(
        root / "cache.json",
        dict(
            split=file_sha256(root / "split.json"),
            thresholds=limits,
            counts=counts,
            hashes={k: file_sha256(root / k) for k in ("rgb.npy", "quality.npz")},
        ),
    )
    print("RGB complete", seen, counts, flush=True)
