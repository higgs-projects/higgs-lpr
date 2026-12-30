"""Model selection uses two disjoint development pools, never public test predictions."""

from statistics import mean

import numpy as np

from experiments.ocr.paired import batches
from training import PROVINCES
from training.recognition import INPUTS
from training.recognition.train import validate
from training.sampling.degradation import blur, lighting

from ..vision.train import predict

HARD = (
    "low_detail",
    "weak_vertical_edges",
    "dark",
    "bright",
    "clipped",
    "low_contrast",
    "small",
    "tilted",
    "perspective",
)


def score(truth, predictions, groups):
    province, first = truth.astype("U1"), predictions.astype("U1")
    hit = truth == predictions
    slices = {}
    for name, mask in groups.items():
        n = int(mask.sum())
        if n:
            slices[name] = dict(
                plates=n,
                exact=int(hit[mask].sum()),
                accuracy=float(hit[mask].mean()),
                prefix_correct=int((province[mask] == first[mask]).sum()),
            )
    prefixes = {}
    for p in PROVINCES:
        keep = province == p
        if keep.any():
            prefixes[p] = dict(plates=int(keep.sum()), accuracy=float((first[keep] == p).mean()))
    eligible = [v["accuracy"] for v in prefixes.values() if v["plates"] >= 30]
    hard = [slices[k]["accuracy"] for k in HARD if k in slices]
    if not eligible or not hard:
        raise ValueError("Insufficient development coverage")
    return dict(
        plates=len(hit),
        exact=int(hit.sum()),
        hard_macro=mean(hard),
        prefix_macro=mean(eligible),
        wan_to_chuan=int(((province == "皖") & (first == "川")).sum()),
        chuan_to_wan=int(((province == "川") & (first == "皖")).sum()),
        slices=slices,
        prefixes=prefixes,
    )


class Validation:
    def __init__(self, pool, seal, data, seed):
        images, numbers, _ = data
        n = seal["train"]
        self.dev = np.arange(n, n + seal["dev"])
        self.val = np.arange(n + seal["dev"], len(numbers))
        if len(self.val) != seal["val"]:
            raise ValueError("Validation split size mismatch")
        with np.load(pool / "dev.npz") as masks:
            self.groups = dict(masks)
        # A fixed, paired stress probe. Its synthetic scores never enter public accuracy.
        rng = np.random.default_rng([seed, 790])
        rows = rng.choice(self.dev, min(4096, len(self.dev)), replace=False)
        self.targets = numbers[rows]
        self.probes = {
            name: np.stack([fn(images[j], rng) for j in rows])
            for name, fn in (("blur", blur), ("lighting", lighting))
        }

    def __call__(self, model, args, data):
        model.eval()
        batch = args.recognition_batch
        row = validate(model, batches(data, self.val, args), INPUTS[args.recognizer], by_province=True)
        predictions = predict(model, data[0], self.dev, batch)
        dev = score(data[1][self.dev], predictions, self.groups)
        stress = {
            name: float((predict(model, images, np.arange(len(images)), batch) == self.targets).mean())
            for name, images in self.probes.items()
        }
        selection = (
            0.4 * row["exact"] / row["plates"]
            + 0.30 * dev["hard_macro"]
            + 0.15 * dev["prefix_macro"]
            + 0.15 * mean(stress.values())
        )
        row.update(development=dev, stress=stress, selection_score=selection)
        print(
            "hard",
            dev["hard_macro"],
            "prefix",
            dev["prefix_macro"],
            "stress",
            stress,
            "score",
            selection,
            flush=True,
        )
        return row
