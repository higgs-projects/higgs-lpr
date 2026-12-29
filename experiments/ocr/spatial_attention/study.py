"""Matched full-pool SpatialAttention experiments with a single frozen feature cache."""

import argparse
import json
from pathlib import Path

import torch

from training import OUTPUT, file_sha256
from training.artifacts import write_json
from training.cli import parse_args
from training.data.commands import check_data
from training.data.manifest import crops
from training.pipeline import prepare_recognition_data, run_metadata
from training.recognition import INPUTS
from training.recognition.samples import training_crops
from training.recognition.spatial_attention.net import SpatialAttention
from training.recognition.spatial_attention.train import extract_features

from .. import study_input
from ..sources import experiment_sources


def settings(run):
    return parse_args(
        [
            "train",
            "--run",
            run,
            "--recognizer",
            "spatial_attention",
            "--target",
            "recognition",
            "--recipe",
            "mixed",
            "--device",
            "mps",
            "--recognition-epochs",
            "15",
            "--recognition-batch",
            "32",
            "--color",
        ],
        output=OUTPUT,
    )


def prepare(args, root, previous):
    """Check all manifests and every sampling permutation before extracting frozen features."""
    print("MPS preflight", torch.ones(4, device="mps").sum().item(), flush=True)
    data = check_data(args)
    meta = run_metadata(args, ("recognition",), data)
    meta["experiment_source"] = experiment_sources("heads")
    root.mkdir(parents=True, exist_ok=False)
    print("Preparing mixed sampling", flush=True)
    meta.update(prepare_recognition_data(args, root, previous=previous))
    meta = json.loads(json.dumps(meta, default=str))
    base = json.loads((previous / "run.json").read_bytes())
    for key in ("initial", "data", "rectification", "sampling", "color"):
        if meta[key] != base[key]:
            raise ValueError(f"{key} changed from {previous.name}, cannot run matched study")
    for item in meta["sampling"]["epochs"]:
        order = Path("sampling") / f"{item['epoch']}.npy"
        if file_sha256(previous / order) != item["sha256"] or file_sha256(root / order) != item["sha256"]:
            raise ValueError(f"Unmatched order: {order}")
    print("Matched", previous.name, "pool", meta["sampling"]["real"], "all orders verified", flush=True)
    meta["study"] = {"previous": previous.name, "distillation": False, "features": {}}
    write_json(root / "run.json", meta)
    args.data = args.tasks["recognition"]
    torch.manual_seed(args.seed)
    model = SpatialAttention.restore(args.recognition_weights, args.recognition_device)
    streams = {
        "train": training_crops(args, root),
        "val": crops(
            args.data,
            "val",
            scenes=args.scenes,
            size=INPUTS[args.recognizer].size,
            rectification=args.rectification,
        ),
    }
    for split, stream in streams.items():
        features = extract_features(model, stream, split, keep_reference=False)
        expected = meta["sampling"]["real"] if split == "train" else data["recognition"]["val"]["plates"]
        if len(features[3]) != expected:
            raise ValueError(f"Unexpected {split} cache length")
        path = root / f"{split}.pt"
        torch.save(features, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        meta["study"]["features"][split] = file_sha256(path)
        write_json(root / "run.json", meta)
        print(split, "complete", expected, flush=True)
        del features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    parser.add_argument("--run", required=True)
    parser.add_argument("--previous")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--svtr", type=Path)
    opts = parser.parse_args()
    args = settings(opts.run)
    root = OUTPUT / args.run
    torch.set_num_threads(3)
    if opts.stage == "prepare":
        if not opts.previous:
            parser.error("prepare requires --previous")
        prepare(args, root, study_input(OUTPUT, settings(opts.previous).run))
    elif opts.stage in ("queue", "report", "replay"):
        from .queue import run_queue
        from .report import render, replay

        if not opts.reference or not opts.svtr:
            parser.error("queue, report and replay require --reference and --svtr")
        action = {"queue": run_queue, "report": render, "replay": replay}[opts.stage]
        action(root, opts.reference.resolve(), opts.svtr.resolve())
    else:
        from .ablation import fit

        fit(args, root, opts.stage)


if __name__ == "__main__":
    main()
