"""Cache rectified RGB pixels, never frozen backbone activations."""

from itertools import chain

import numpy as np

from training import file_sha256
from training.artifacts import write_json
from training.data.manifest import samples
from training.sampling.quality import SIZE, measure

from ...inputs import rebuild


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
    groups, limits = measure(
        stream,
        index["numbers"],
        index["sources"],
        index["split"] == "train",
        excluded=index["split"] == "excluded",
        cache=cache,
    )
    cache.flush()
    del cache
    temp.replace(path)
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
    print("RGB complete", np.count_nonzero(index["split"] != "excluded"), counts, flush=True)
