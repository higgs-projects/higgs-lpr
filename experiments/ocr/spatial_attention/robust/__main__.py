"""Prepare immutable A–E orders once, then run one independently resumable CUDA arm."""

import argparse
import json
import os
import traceback
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

from experiments.ocr.paired import fit
from experiments.ocr.recipe import paired_recipes
from training import OUTPUT, file_sha256
from training.artifacts import pin, read, verify, write_json
from training.evaluation import SOURCES
from training.sampling.orders import shared_orders
from training.sampling.recipe import standalone

from ..context.__main__ import exclusive
from ..context.compare import evaluate, protocol
from . import ARMS, CONFIG, ROOT, arguments
from .report import render
from .validation import Validation

POOL = ROOT / "pool"
PREVIOUS = OUTPUT / "baselines/spatial-02"


def plan(args):
    seal = read(POOL / "seal.json")
    for name, digest in seal["hashes"].items():
        verify(POOL / name, digest)
    verify(Path(args.recipe["path"]), seal["hashes"]["recipe.toml"])
    recipes = paired_recipes(args.recipe, {k.upper(): v for k, v in CONFIG["changes"].items()})
    initial = dict(recognition=file_sha256(args.recognition_weights))
    verify(args.recognition_weights, read(OUTPUT / "context-06/plan.json")["initial"]["recognition"])
    evidence = dict(
        study=CONFIG,
        recipes=recipes,
        seed=args.seed,
        initial=initial,
        inputs=file_sha256(POOL / "seal.json"),
        public=protocol(args.library_root),
        color=file_sha256(PREVIOUS.with_name("spatial-02-color") / "run.json"),
        train=seal["train"],
        dev=seal["dev"],
        validation=seal["val"],
        score=dict(validation=0.4, hard=0.30, prefix=0.15, stress=0.15),
    )
    with exclusive(ROOT / "prepare.lock"):
        dest = ROOT / "orders"
        if not dest.exists():
            with TemporaryDirectory(dir=ROOT) as tmp:
                folder = Path(tmp) / "orders"
                folder.mkdir()
                with np.load(POOL / "rows.npz") as archive:
                    schedules = dict(
                        shared_orders(folder, dict(archive), recipes, CONFIG["epochs"], args.seed)
                    )
                write_json(folder / "orders.json", schedules)
                for arm, recipe in recipes.items():
                    (folder / f"{arm}.toml").write_text(standalone(recipe), encoding="utf-8")
                folder.rename(dest)
        schedules = read(dest / "orders.json")
        for arm, schedule in schedules.items():
            if (dest / f"{arm}.toml").read_text() != standalone(recipes[arm]):
                raise ValueError("Recipe changed after scheduling")
            for item in schedule["epochs"]:
                verify(dest / schedule["folder"] / f"{item['epoch']}.npy", item["sha256"])
        evidence["orders"] = file_sha256(dest / "orders.json")
        pin(ROOT / "plan.json", evidence)
        for arm in ARMS:
            worker = ROOT / "workers" / arm
            worker.mkdir(parents=True, exist_ok=True)
            (worker / "queue.lock").touch(exist_ok=True)
            if not (worker / "status.json").exists():
                write_json(worker / "status.json", dict(state="planned", arm=arm))
    print("Verified orders", {k: (v["covered"], v["folder"]) for k, v in schedules.items()}, flush=True)


def train(args, arm, status):
    key = arm.upper()
    evidence = read(ROOT / "plan.json")
    if CONFIG != evidence["study"] or protocol(args.library_root) != evidence["public"]:
        raise ValueError("Study or public protocol changed")
    verify(POOL / "seal.json", evidence["inputs"])
    seal = read(POOL / "seal.json")
    for name in ("rows.npz", "dev.npz", "rgb.npy"):
        verify(POOL / name, seal["hashes"][name])
    verify(PREVIOUS.with_name("spatial-02-color") / "run.json", evidence["color"])
    verify(ROOT / "orders/orders.json", evidence["orders"])
    schedule = read(ROOT / "orders/orders.json")[key]
    folder = OUTPUT / f"{ROOT.name}-{arm}"
    args.run = folder.name
    args._color_excluded = set(seal["color_excluded"])
    args.order_folder = ROOT / "orders" / schedule["folder"]
    with np.load(POOL / "rows.npz") as rows:
        data = (np.load(POOL / "rgb.npy", mmap_mode="r"), rows["numbers"], rows["colors"])
    manifest = dict(
        args={k: v for k, v in vars(args).items() if not k.startswith("_")},
        initial=evidence["initial"],
        sampling=schedule,
        study=dict(
            root=ROOT.name, arm=arm, recipe=evidence["recipes"][key], plan=file_sha256(ROOT / "plan.json")
        ),
    )
    manifest = json.loads(json.dumps(manifest, default=str))
    status("training")
    with folder.with_suffix(".log").open("a", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        try:
            validator = Validation(POOL, seal, data, args.seed)
            fit(args, ROOT, folder, PREVIOUS, arm, data, manifest, validator=validator)
            torch.cuda.empty_cache()
            for source in SOURCES:
                status("evaluating", source=source)
                evaluate(args.library_root, folder, source, folder / "benchmarks")
            with exclusive(ROOT / "report.lock"):
                completed = ROOT / "completed"
                completed.mkdir(exist_ok=True)
                render({a for a in ARMS if a == arm or (completed / a).exists()})
                (completed / arm).touch()
            print("finished", flush=True)
        except Exception:
            traceback.print_exc()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--arm", choices=ARMS)
    opts = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    args = arguments()
    if opts.plan:
        plan(args)
        return
    arm = opts.arm
    worker = ROOT / "workers" / arm

    def status(state, **details):
        write_json(
            worker / "status.json",
            dict(
                time=datetime.now().astimezone().isoformat(),
                state=state,
                device="cuda",
                gpu=os.environ.get("HIGGS_GPU"),
                network=args.recognizer,
                arm=arm,
                run=f"{ROOT.name}-{arm}",
                **details,
            ),
        )
        print(arm, state, details, flush=True)

    with exclusive(worker / "queue.lock", wait=False):
        try:
            if not (ROOT / "completed" / arm).exists():
                if torch.cuda.device_count() != 1:
                    raise RuntimeError("Expected one visible P40 per process")
                status("verifying")
                train(args, arm, status)
            status("complete")
        except Exception as exc:
            status("failed", error=str(exc))
            raise


if __name__ == "__main__":
    main()
