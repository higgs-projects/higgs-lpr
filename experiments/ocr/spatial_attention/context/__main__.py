"""Run all arms on MPS or one independent arm per CUDA process."""

import argparse
import fcntl
import json
import os
import traceback
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime

import cv2
import numpy as np
import torch

from experiments.ocr.paired import fit
from training import OUTPUT, file_sha256
from training.artifacts import pin, read, verify, write_json
from training.evaluation import SOURCES
from training.recipes.ablation import paired_recipes

from . import ARMS, CONFIG, ROOT, arguments, optimizer
from .compare import evaluate, protocol, render
from .prepare import cache

PREVIOUS = OUTPUT / "baselines/spatial-02"


@contextmanager
def exclusive(path, *, wait=True):
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        yield


def prepare(args):
    # Serialize pool creation and the immutable plan only. Training uses read-only memory maps.
    with exclusive(ROOT / "prepare.lock"):
        sampling, seal = cache(args)
        pool = ROOT / "pool"
        recipe = paired_recipes(args.recipe, {"D": CONFIG["augmentation"]})["D"]
        initial = read(OUTPUT / "ocr-05-spatial-attention-d/run.json")["initial"]
        verify(args.recognition_weights, initial["recognition"])
        plan = dict(
            study=CONFIG,
            recipe=recipe,
            initial=initial,
            seed=args.seed,
            device=args.recognition_device,
            inputs=file_sha256(pool / "seal.json"),
            public=protocol(args.library_root),
            color=file_sha256(PREVIOUS.with_name("spatial-02-color") / "run.json"),
            optimizers={arm: optimizer(arm) for arm in ARMS},
        )
        pin(ROOT / "plan.json", plan)
    data = tuple(
        np.load(pool / f"{key}.npy", mmap_mode="r" if key == "rgb" else None, allow_pickle=False)
        for key in ("rgb", "numbers", "colors")
    )
    if any(len(x) != sampling["real"] + seal["validation"] for x in data):
        raise ValueError("Unexpected train/validation boundary")
    args.order_folder = pool / "sampling"
    args._color_excluded = set(seal["color_excluded"])
    return data, sampling, recipe, initial


def publish_results(arm):
    # Ignore partially written benchmarks from a peer which is still evaluating.
    with exclusive(ROOT / "report.lock"):
        completed = ROOT / "completed"
        completed.mkdir(exist_ok=True)
        done = {a: OUTPUT / f"{ROOT.name}-{a}" for a in ARMS if a == arm or (completed / a).exists()}
        render(done)
        (completed / arm).touch()


def run(device, arms, status):
    available = torch.cuda.is_available() if device == "cuda" else torch.backends.mps.is_available()
    if not available:
        raise RuntimeError(f"Requested device is unavailable: {device}")
    if device == "cuda" and torch.cuda.device_count() != 1:
        raise RuntimeError("Use experiments/linux/run to select a single GPU")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    args = arguments(device)
    status("verifying")
    data, sampling, recipe, initial = prepare(args)
    for arm in arms:
        folder = OUTPUT / f"{ROOT.name}-{arm}"
        args.run = folder.name
        args.study_optimizer = optimizer(arm)
        manifest = dict(
            args={k: v for k, v in vars(args).items() if not k.startswith("_")},
            initial=initial,
            sampling=sampling,
            study=dict(root=ROOT.name, arm=arm, recipe=recipe, plan=file_sha256(ROOT / "plan.json")),
        )
        manifest = json.loads(json.dumps(manifest, default=str))
        stage = dict(network="spatial_attention", run=folder.name, arm=arm)
        status("training", **stage)
        with (
            folder.with_suffix(".log").open("a", buffering=1) as log,
            redirect_stdout(log),
            redirect_stderr(log),
        ):
            try:
                fit(args, ROOT, folder, PREVIOUS, arm, data, manifest)
                if device == "cuda":
                    torch.cuda.empty_cache()
                else:
                    torch.mps.empty_cache()
                for key in SOURCES:
                    status("evaluating", source=key, **stage)
                    evaluate(args.library_root, folder, key, folder / "benchmarks")
                publish_results(arm)
                print("finished", flush=True)
            except Exception:
                traceback.print_exc()
                raise
    status("complete", arms=list(arms))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps", "cuda"), default="mps")
    parser.add_argument("--arm", choices=ARMS)
    opts = parser.parse_args()
    if (opts.device == "cuda") != bool(opts.arm):
        parser.error("CUDA requires one --arm per process. MPS runs the full queue.")
    worker = ROOT / "workers" / opts.arm if opts.arm else ROOT
    worker.mkdir(parents=True, exist_ok=True)
    arms = [opts.arm] if opts.arm else ARMS

    def status(state, **fields):
        write_json(
            worker / "status.json",
            dict(
                time=datetime.now().astimezone().isoformat(),
                state=state,
                device=opts.device,
                gpu=os.getenv("HIGGS_GPU"),
                **fields,
            ),
        )
        print(state, fields, flush=True)

    with exclusive(worker / "queue.lock", wait=False):
        try:
            run(opts.device, arms, status)
        except Exception as exc:
            status("failed", error=str(exc))
            raise


if __name__ == "__main__":
    main()
