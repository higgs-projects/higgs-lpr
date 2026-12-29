"""Queue one image-level study after the frozen-head study and resume by complete epochs."""

import argparse
import fcntl
import json
import shutil
import time
import traceback
from contextlib import redirect_stdout
from copy import copy, deepcopy

import cv2
import numpy as np
import torch

from training import OUTPUT, file_sha256
from training.artifacts import read, verify, write_json
from training.data.commands import check_data
from training.data.manifest import rectification_metadata
from training.evaluation import required
from training.pipeline import run_metadata
from training.recognition.export import export
from training.sampling.cohort import build_index, plan

from ... import study_input
from ...inputs import rebuild
from ...sources import experiment_sources
from ..ablation import ARMS as PRIOR_ARMS
from ..ablation import BEST
from ..queue import execute
from ..report import SOURCES, observation
from ..study import settings
from .cache import SIZE, build_cache
from .metrics import measure
from .train import ARMS, initial_model, predict, train_arm, validation_rows


def prepare(args, root, previous):
    if not (root / "split.json").exists():
        pool = copy(args)
        info = rebuild(pool, previous)
        build_index(pool, root, info, file_sha256(previous / "run.json"))
    split = read(root / "split.json")
    verify(previous / "run.json", split["baseline_sha256"])
    verify(root / "index.npz", split["index_sha256"])
    with np.load(root / "index.npz", allow_pickle=False) as data:
        index = dict(data)
    path = root / "orders.json"
    if not path.exists():
        orders = plan(args, root, index)
        orders["split_sha256"] = file_sha256(root / "split.json")
        write_json(path, orders)
    orders = read(path)
    verify(root / "split.json", orders["split_sha256"])
    verify(args.recipe["path"], orders["recipe_sha256"])
    if (
        len(orders["epochs"]) != args.recognition_epochs
        or orders["seed"] != split["seed"]
        or split["seed"] != args.seed
    ):
        raise ValueError("Seed or training duration changed")
    for item in orders["epochs"]:
        verify(root / "sampling" / f"{item['epoch']}.npy", item["sha256"])
    return index, orders


def wait_for(previous):
    print("Waiting for all six evaluations in", previous, flush=True)
    log = previous / "queue.log"
    while not log.is_file() or "All SpatialAttention runs finished" not in log.read_text():
        time.sleep(60)
    for arm in PRIOR_ARMS:
        for source in SOURCES:
            observation(previous.with_name(f"{previous.name}-{arm}"), source)


def initialize(args, root, previous, index, orders):
    print("Checking data, MPS and checkpoint identity", flush=True)
    print("MPS", torch.ones(1, device="mps").item(), flush=True)
    baseline = read(previous / "run.json")
    meta = run_metadata(args, ("recognition",), check_data(args))
    meta["rectification"] = rectification_metadata(args.scenes, SIZE, mode=args.rectification)
    meta = json.loads(json.dumps(meta, default=str))
    for name in ("data", "initial", "rectification"):
        if meta[name] != baseline[name]:
            raise ValueError(f"{name} changed since {previous.name}")
    meta["args"]["action"] = "prepare"
    meta["source"] = {k: v for k, v in meta["source"].items() if not k.startswith(("checks/", "monitor/"))}
    meta["experiment_source"] = experiment_sources("vision")
    meta["sampling"] = orders
    meta["study"] = dict(
        previous=previous.name,
        distillation=False,
        frozen_batch_norm=True,
        color_checkpoint=file_sha256(previous.with_name(previous.name + "-color") / "recognition" / BEST),
    )
    manifest = root / "run.json"
    if manifest.exists() and read(manifest) != meta:
        raise ValueError("Experiment or source changed. Use a new run name.")
    write_json(manifest, meta)
    if not (root / "cache.json").exists():
        build_cache(copy(args), root, previous, index)
    cache = read(root / "cache.json")
    verify(root / "split.json", cache["split"])
    for name, digest in cache["hashes"].items():
        verify(root / name, digest)
    images = np.load(root / "rgb.npy", mmap_mode="r", allow_pickle=False)
    with np.load(root / "quality.npz", allow_pickle=False) as data:
        quality = dict(data)
    rows = validation_rows(index)
    model = initial_model(args, previous)
    reference = predict(model, images, rows, args.recognition_batch)
    result = measure(index, quality, rows, reference, reference)
    print(
        "ClearLPR validation",
        result["exact"],
        "/",
        result["plates"],
        "dev",
        result["dev"]["exact"],
        "/",
        result["dev"]["plates"],
        flush=True,
    )
    write_json(root / "reference.json", result)
    return meta, images, quality, reference


def fit(args, root, previous, arm, run, index, prepared):
    meta, images, quality, reference = prepared
    meta = deepcopy(meta)
    meta["args"].update(action="train", run=run.name, color=False)
    meta["study"].update(arm=arm, cache=root.name, cache_sha256=file_sha256(root / "cache.json"))
    folder = run / "recognition"
    manifest = run / "run.json"
    if manifest.exists():
        saved = read(manifest)
        if any(saved[key] != value for key, value in meta.items()):
            raise ValueError("Different experiment configuration")
        if (run / "models").exists():
            for name, digest in saved["artifacts"].items():
                verify(run / "models" / name, digest)
            return
    else:
        folder.mkdir(parents=True)
        shutil.copyfile(args.recipe["path"], run / "recipe.toml")
        write_json(manifest, meta)
    model = initial_model(args, previous)
    train_arm(args, root, folder, model, arm, index, quality, images, reference)
    staging = run / "staging"
    staging.mkdir(exist_ok=True)
    export(folder / BEST, staging, recognizer=args.recognizer)
    meta["checkpoints"] = {"recognition": file_sha256(folder / BEST)}
    meta["artifacts"] = {p.name: file_sha256(p) for p in staging.iterdir()}
    write_json(manifest, meta)
    staging.rename(run / "models")
    print("Exported", run.name, flush=True)


def evaluate(run, root, previous, reference):
    for key in ("clpd", "crpd", "ccpd2020", "cblprd", "ccpd2019", "internal"):
        if key == "internal":
            if not (run / "test.json").is_file():
                execute(run, "training", "evaluate", "--run", run.name)
        elif not (run / "benchmarks" / f"{key}.province.json").is_file():
            execute(
                run,
                "training.benchmark",
                key,
                "--models",
                str(run / "models"),
                "--by-province",
                "--workers",
                "2",
                "--output",
                str(run / "benchmarks"),
            )
        render(root, previous, reference)
    with (run.parent / f"{run.name}.log").open("a") as out:
        print("finished", file=out)


def render(root, previous, reference):
    runs = {
        "ClearLPR": reference,
        "mixed-01": study_input(OUTPUT, read(previous / "run.json")["study"]["previous"]),
    }
    runs.update({arm: previous.with_name(f"{previous.name}-{arm}") for arm in PRIOR_ARMS})
    runs.update({arm: root.with_name(f"{root.name}-{arm}") for arm in ARMS})
    lines = [
        "# SpatialAttention 解冻实验",
        "",
        "标注裁图单模型整牌完全匹配率。公开集与内部测试有重叠，各列独立计算。CBLPRD 为合成验证集。",
        "",
        "| 模型 | " + " | ".join(SOURCES) + " |",
        "| --- |" + " ---: |" * len(SOURCES),
    ]
    identity, details = {}, {}
    for name, run in runs.items():
        row, details[name] = [name], {}
        for key in SOURCES:
            path = run / ("test.json" if key == "internal" else f"benchmarks/{key}.province.json")
            if name != "ClearLPR" and not path.exists():
                row.append("—")
                continue
            protocol, counts = observation(run, key, reference=name == "ClearLPR")
            if identity.setdefault(key, protocol) != protocol:
                raise ValueError(f"Protocol or denominator mismatch: {name} {key}")
            n, correct = counts["plates"], counts["exact"]
            row.append(f"{100 * correct / n:.3f}%")
            details[name][key] = dict(plates=n, exact=correct, need_995=max(0, required(n) - correct))
            if key != "internal":
                outside = counts.get("outside_vocabulary", 0)
                supported = counts["evaluated"] - outside
                details[name][key].update(
                    outside_vocabulary=outside,
                    supported=supported,
                    supported_accuracy=correct / supported if supported else None,
                )
        lines.append("| " + " | ".join(row) + " |")
    lines.extend(["", "[整牌计数、字表内准确率和距 99.5% 还需读对的块数](comparison.json)"])
    write_json(root / "comparison.json", details)
    path = root / "comparison.md"
    path.with_suffix(".tmp").write_text("\n".join(lines) + "\n")
    path.with_suffix(".tmp").replace(path)


def main(*, replay=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "queue", "report"))
    parser.add_argument("--run", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--reference", default="baselines/reference-comparison-mixed-01/clearlpr")
    opts = parser.parse_args()
    args = settings(opts.run)
    root, reference = OUTPUT / args.run, OUTPUT / opts.reference
    previous = study_input(OUTPUT, settings(opts.after).run)
    if (
        root == previous
        or (root / "run.json").exists()
        and read(root / "run.json")["args"]["action"] != "prepare"
    ):
        parser.error("Choose a new study name")
    from ...snapshots import run_saved

    if not replay and run_saved(root, previous, opts.stage, reference=reference, vision=True):
        return
    root.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with (root / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        render(root, previous, reference)
        if opts.stage == "report":
            return
        index, orders = prepare(args, root, previous)
        print("Verified", orders["covered"], "training images,", len(orders["epochs"]), "orders", flush=True)
        if opts.stage == "plan":
            return
        wait_for(previous)
        render(root, previous, reference)
        prepared = initialize(args, root, previous, index, orders)
        for arm in ARMS:
            run = root.with_name(f"{root.name}-{arm}")
            print("Training", run.name, flush=True)
            with (run.parent / f"{run.name}.log").open("a", buffering=1) as out, redirect_stdout(out):
                try:
                    fit(args, root, previous, arm, run, index, prepared)
                except Exception:
                    traceback.print_exc(file=out)
                    raise
            print("Evaluating", run.name, flush=True)
            evaluate(run, root, previous, reference)
        print("All image-level experiments finished", flush=True)


if __name__ == "__main__":
    main()
