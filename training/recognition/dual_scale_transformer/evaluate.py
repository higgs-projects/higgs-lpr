"""Report exact OCR on all annotated plates and colour metrics on the labelled subset."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from training import COLORS, file_sha256
from training.cli import positive_int
from training.data.paths import settings

from .. import DUAL_SCALE_CHECKPOINT, outcome
from ..labels import decode, truth
from .correction import CharacterCorrector, compare
from .data import Plates
from .net import DualScaleTransformer
from .supervision import PROVINCES


def load_run(folder, device, signatures=None):
    info = json.loads((folder / "fit.json").read_bytes())
    if signatures is not None and signatures != info.get("data"):
        raise ValueError("Checkpoint is from a different data protocol")
    path = folder / DUAL_SCALE_CHECKPOINT
    if not path.is_file():
        # Earlier research runs store the same state dict under a shorter filename.
        candidates = [p for p in folder.glob("recog_*.pt") if file_sha256(p) == info["checkpoint"]]
        if len(candidates) != 1:
            raise ValueError("Expected one checkpoint matching fit.json")
        path = candidates[0]
    if file_sha256(path) != info["checkpoint"]:
        raise ValueError("Checkpoint does not match fit.json")
    model = DualScaleTransformer.restore(path, device)
    if "colors" in info and info["colors"] != (COLORS if model.color is not None else []):
        raise ValueError("Incompatible checkpoint colour classes")
    return model, info


@torch.inference_mode()
def evaluate(model, data, batch, device, *, camera_seed=None):
    model.eval()
    counts, corrections = Counter(), Counter()
    paired = isinstance(getattr(model, "corrector", None), CharacterCorrector)
    support, matches = Counter(), Counter()
    matrix = np.zeros((len(COLORS), len(COLORS)), dtype=np.int64)
    joint = 0
    images = Counter()
    options = {}
    if camera_seed is not None:
        if not paired:
            raise ValueError("The camera diagnostic requires a mixture checkpoint")
        options = dict(rng=np.random.default_rng(camera_seed), order=np.arange(len(data)), camera=True)
    for ids, small, large, *clean in data.batches(batch, device, **options):
        if paired:
            outputs, raw, restored = model(small, large, details=True)
            before = decode(raw.cpu().numpy())
        else:
            outputs = model(small, large)
        predictions = decode(outputs.characters.cpu().numpy())
        numbers = truth(data.labels[ids])
        if clean:
            # MSE over RGB in [-1,1]. Exclude identity pairs from the PSNR denominator.
            mse = (small - clean[0]).square().mean((1, 2, 3)).cpu().numpy()
            after = (restored - clean[0]).square().mean((1, 2, 3)).cpu().numpy()
            degraded = mse > 0
            images["degraded"] += int(degraded.sum())
            images["input_mse"] += float(mse[degraded].sum())
            images["output_mse"] += float(after[degraded].sum())
            images["correct"] += int((numbers[degraded] == predictions[degraded]).sum())
        for i, (n, p) in enumerate(zip(numbers, predictions, strict=True)):
            if paired:
                compare(corrections, n, before[i], p)
            counts[outcome(n, p)] += 1
            if n[0] in PROVINCES:
                support[n[0]] += 1
                matches[n[0]] += int(n == p)
        if outputs.colors is not None:
            expected = data.colors[ids]
            known = expected >= 0
            predicted = outputs.colors.argmax(-1).cpu().numpy()
            np.add.at(matrix, (expected[known], predicted[known]), 1)
            joint += int(((numbers == predictions) & (expected == predicted) & known).sum())
    correct = counts["ok"]
    result = dict(correct=correct, plates=len(data), exact=correct / len(data), outcomes=dict(counts))
    if paired:
        result["corrections"] = dict(corrections)
    if images["degraded"]:
        n = images["degraded"]
        result["camera"] = dict(
            seed=camera_seed,
            degraded=n,
            correct=images["correct"],
            input_psnr=10 * math.log10(4 * n / images["input_mse"]),
            output_psnr=10 * math.log10(4 * n / max(images["output_mse"], 1e-12)),
        )
    if support:
        result["provinces"] = {p: dict(plates=n, correct=matches[p]) for p, n in support.items()}
        result["province_macro"] = sum(matches[p] / n for p, n in support.items()) / len(support)
    if model.color is not None:
        labelled, matched = int(matrix.sum()), int(matrix.trace())
        result.update(
            color_labels=labelled,
            color_correct=matched,
            color_accuracy=matched / labelled if labelled else None,
            joint_correct=joint,
            joint_accuracy=joint / labelled if labelled else None,
            color_order=COLORS,
            color_confusion=matrix.tolist(),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--camera-seed", type=int, help="paired degradation diagnostic on validation only")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--batch", type=positive_int, default=32)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    if args.camera_seed is not None and args.split != "val":
        parser.error("--camera-seed requires --split val")
    folder = settings(args.config, root=args.root).tasks["detector"]
    published = json.loads((folder / "metadata/dataset.json").read_bytes())["splits"]
    model, info = load_run(args.folder, args.device, {k: published[k] for k in ("train", "val")})
    data = Plates(folder, args.split)
    result = evaluate(model, data, args.batch, args.device, camera_seed=args.camera_seed)
    task = "annotated_crop_ocr_color" if model.color is not None else "annotated_crop_ocr"
    result.update(
        split=args.split,
        task="camera_diagnostic" if args.camera_seed is not None else task,
        data=data.signature,
        checkpoint=info["checkpoint"],
    )
    print(json.dumps(result, indent=2))
