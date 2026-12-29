"""Materialize one shared RGB cache and one immutable sequence of epoch orders."""

from concurrent.futures import ThreadPoolExecutor
from copy import copy
from itertools import batched, chain
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from training import file_sha256
from training.artifacts import read, verify, write_json
from training.data.manifest import samples
from training.recognition import INPUTS
from training.sampling.sampler import prepare
from training.sampling.samples import training_samples

from . import CONFIG, ROOT, arguments


def materialize(args, folder):
    # Pool generation must not change the invocation saved in the training manifest.
    args = copy(args)
    data = args.data = args.tasks["recognition"]
    info = prepare(args, data, folder, range(1, args.recognition_epochs + 1))
    if info["synthetic"] or "custom" in info["sources"]:
        raise ValueError("Expected public real sources only")
    write_json(folder / "run.json", {"sampling": info})
    print("Pool", info["sources"], flush=True)
    val = list(samples(data, "val", scenes=args.scenes, rectification=args.rectification))
    stream = chain(training_samples(args, folder), val)
    size = INPUTS[args.recognizer].size
    count = info["real"] + len(val)
    pixels = np.lib.format.open_memmap(
        folder / "rgb.npy", mode="w+", dtype=np.uint8, shape=(count, *size[::-1], 3)
    )
    numbers = []
    colors = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for batch in batched(zip(range(count), stream, strict=True), 128):
            ids, items = zip(*batch)
            for idx, item, bgr in zip(ids, items, pool.map(lambda s: s.read(size), items), strict=True):
                pixels[idx] = bgr[:, :, ::-1]
                numbers.append(item.number)
                colors.append(item.color)
            if len(numbers) % 16384 == 0:
                print("RGB", len(numbers), "/", count, flush=True)
    pixels.flush()
    del pixels
    np.save(folder / "numbers.npy", np.array(numbers))
    np.save(folder / "colors.npy", np.array(colors, dtype=np.int64))
    write_json(
        folder / "seal.json",
        dict(
            config=CONFIG,
            validation=len(val),
            color_excluded=sorted(getattr(args, "_color_excluded", [])),
            hashes={p.name: file_sha256(p) for p in folder.iterdir() if p.is_file()},
        ),
    )


def cache(args):
    ROOT.mkdir(exist_ok=True)
    dest = ROOT / "pool"
    if not dest.exists():
        cv2.setNumThreads(1)
        with TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp) / "pool"
            folder.mkdir()
            materialize(args, folder)
            folder.rename(dest)
    seal = read(dest / "seal.json")
    if seal["config"] != CONFIG:
        raise ValueError("Cached configuration changed")
    for name, digest in seal["hashes"].items():
        verify(dest / name, digest)
    info = read(dest / "run.json")["sampling"]
    verify(Path(args.recipe["path"]), info["recipe_sha256"])
    for row in info["epochs"]:
        verify(dest / "sampling" / f"{row['epoch']}.npy", row["sha256"])
    print("Verified pool", info["real"], "validation", seal["validation"], flush=True)
    return info, seal


if __name__ == "__main__":
    cache(arguments())
