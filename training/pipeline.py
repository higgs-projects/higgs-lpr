"""Run independent detection and recognition jobs, publishing only complete ONNX exports."""

import json
import multiprocessing
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from . import OUTPUT, ROOT, file_sha256
from .artifacts import read, write_json
from .data.manifest import rectification_metadata
from .detector import INITIAL_WEIGHTS as DETECTOR_WEIGHTS
from .recognition import CHECKPOINT_FILES, INPUTS


def initial(target, args):
    if target == "detector":
        return DETECTOR_WEIGHTS
    return args.recognition_weights


def run_target(target, args, run):
    work = run / target
    work.mkdir(exist_ok=getattr(args, "_restart", False))
    os.environ.update(
        XDG_CACHE_HOME=str(work / ".cache"),
        MPLCONFIGDIR=str(work / ".mpl"),
        YOLO_CONFIG_DIR=str(work / ".config"),
        YOLO_OFFLINE="true",
        YOLO_AUTOINSTALL="false",
    )
    if target == "detector" and args.action == "train" and args.detector_device == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import torch

    torch.set_num_threads(3)
    if target == "detector":
        from .detector.export import export
    else:
        from functools import partial

        from .recognition.export import export as export_recognition

        export = partial(
            export_recognition, recognizer=args.recognizer, color_ready=args.action != "train" or bool(args.color)
        )

    weights = initial(target, args)
    if args.action == "train":
        if target == "detector":
            from .detector.train import train
        elif args.recognizer in ("cnn_ctc", "svtr") or args.full_network:
            from .recognition.train import train
        elif args.recognizer == "clearlpr":
            from .recognition.clearlpr.train import train
        else:
            raise ValueError(f"No training recipe for {args.recognizer}")
        if args.tasks:
            args = copy(args)
            args.data = args.tasks[target]
        torch.manual_seed(args.seed)
        if target == "detector" or not args.color_only:
            train(args, work)
        if target == "recognition" and args.color:
            from .color.train import train as train_color

            train_color(args, work)
        weights = work / ("best.pt" if target == "detector" else CHECKPOINT_FILES[args.recognizer])
    export(weights, run / "staging")
    return file_sha256(weights)


def protect_custom_tests(args, meta):
    """Guard shared detector and plain OCR runs. Recipe OCR freezes its own holdouts."""
    if not getattr(args, "custom_tests", None):
        return
    from .data.custom import test_catalog

    protocol, rows = test_catalog(args.custom_tests)
    if rows:
        meta["custom_test"] = protocol
        args._test_holdout = (
            {p["number"] for row in rows for p in row["plates"]},
            {row["sha256"] for row in rows},
        )


def prepare_recognition_data(args, run):
    """Filter optional recognition supplements against all splits before starting either job."""
    if args.color:
        for split in ("train", "val"):
            labels = args.color / split / "labels.jsonl"
            if not labels.is_file():
                raise FileNotFoundError(f"Missing separate colour manifest for {args.recognizer} stage 2: {labels}")
    data = args.tasks.get("recognition", args.data)
    summary = {
        "rectification": rectification_metadata(
            args.scenes, INPUTS[args.recognizer].size, mode=args.rectification
        )
    }
    synthetic = None
    if args.recipe:
        from .sampling.sampler import prepare

        summary["sampling"] = prepare(args, data, run, range(1, args.recognition_epochs + 1))
        if "synthetic" in args.recipe:
            synthetic = run / (args.recipe["synthetic"]["source"] + ".jsonl")
    elif holdout := getattr(args, "_test_holdout", None):
        from .data.manifest import number_id, records
        from .sampling.sampler import real_pool

        _, _, _, args._main_selection, excluded = real_pool(data, None, holdout=holdout)
        summary["excluded_main_numbers"] = excluded
        if args.color:
            protected = set(map(number_id, holdout[0]))
            args._color_excluded = {
                row["sha256"]
                for _, row in records(args.color, "train")
                if row["sha256"] in holdout[1] or row["plates"][0].get("number_sha256") in protected
            }
    if not args.recipe and args.cblprd:
        from .data import cblprd

        synthetic = run / "cblprd.jsonl"
        summary["cblprd"] = cblprd.prepare(
            args.cblprd,
            data,
            synthetic,
            args.cblprd_per_type,
            args.seed,
            holdout=getattr(args, "_test_holdout", None),
        )
    if args.color:
        from .data import color

        summary["color"] = color.prepare(args.color, data, synthetic)
        excluded = getattr(args, "_color_excluded", ())
        if excluded:
            if len(excluded) >= summary["color"]["train"]["images"]:
                raise ValueError("No colour training images left after isolation")
            summary["color_excluded"] = sorted(excluded)
        if getattr(args, "formal", None):
            color.check_coverage(args.color, summary["color"], excluded)
    return summary


def run_metadata(args, targets, data):
    libraries = ("ultralytics", "torch", "torchvision", "numpy", "opencv-python", "onnx", "onnxruntime")
    sources = {}
    for folder, dirs, files in ROOT.walk():
        dirs[:] = sorted(d for d in dirs if d not in {"output", "datasets", "__pycache__"})
        for name in sorted(files):
            if name.endswith(".py") or (folder == ROOT / "evaluation" and name == "crpd_review.json"):
                path = folder / name
                sources[path.relative_to(ROOT).as_posix()] = file_sha256(path)
    return {
        # Capture CLI settings before the local training pool is loaded into memory.
        "args": vars(args).copy(),
        "data": data,
        "initial": {key: file_sha256(path) if (path := initial(key, args)) else None for key in targets},
        "python": platform.python_version(),
        "packages": {name: version(name) for name in libraries},
        "uv_lock_sha256": file_sha256(ROOT.parent / "uv.lock"),
        "source": sources,
    }


def prepare_run(args, targets, data, run, restart):
    """Regenerate the pool in isolation before allowing a locked worker to resume."""
    meta = run_metadata(args, targets, data)
    run.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=run.parent) as tmp:
        plan = Path(tmp) / "plan"
        plan.mkdir()
        if args.action == "train":
            protect_custom_tests(args, meta)
        if args.action == "train" and "recognition" in targets:
            meta.update(prepare_recognition_data(args, plan))
            if getattr(args, "resume_from", None):
                from .recognition.checkpoint import verify_parent

                meta["recovery"] = verify_parent(run.parent / args.resume_from, meta, args.resume_best)
        if restart:
            previous = read(run / "run.json")
            # The export manifest may already have been written just before a crash.
            for key in ("checkpoints", "artifacts"):
                previous.pop(key, None)
            if previous != json.loads(json.dumps(meta, default=str)):
                raise ValueError("Cannot restart: training data, profile, weights or code changed")
            for path in plan.rglob("*"):
                if path.is_file() and file_sha256(path) != file_sha256(run / path.relative_to(plan)):
                    raise ValueError(f"Cannot restart: training plan changed at {path.name}")
            args._restart = True
        else:
            (plan / "staging").mkdir()
            write_json(plan / "run.json", meta)
            plan.rename(run)
    return meta


def run_pipeline(args, data, *, output=None, restart=False):
    targets = ("detector", "recognition") if args.target == "both" else (args.target,)
    if data and not args.tasks and "detector" in targets:
        if any(data[s].get("scenes", data[s]["images"]) == 0 for s in ("train", "val")):
            raise ValueError(
                "Detector training requires scenes in train and val. Use --target recognition for crops."
            )

    run = (output or OUTPUT) / args.run
    if run.exists() and not restart:
        raise FileExistsError("Run already exists. Choose a new --run name.")
    if restart and not (
        args.action == "train"
        and args.target == "recognition"
        and args.recipe
        and (args.recognizer == "cnn_ctc" or args.full_network)
        and not args.color
        and (run / "staging").is_dir()
        and not (run / "models").exists()
    ):
        raise ValueError("Expected an unfinished full-network OCR run")
    meta = prepare_run(args, targets, data, run, restart)
    staging = run / "staging"
    manifest = run / "run.json"

    if args.action == "train" and args.parallel:
        with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = {}
            for key in targets:
                worker = copy(args)
                if key == "detector":
                    vars(worker).pop("_main_selection", None)
                jobs[key] = pool.submit(run_target, key, worker, run)
            checkpoints = {key: job.result() for key, job in jobs.items()}
    else:
        checkpoints = {key: run_target(key, args, run) for key in targets}

    meta["checkpoints"] = checkpoints
    meta["artifacts"] = {path.name: file_sha256(path) for path in sorted(staging.iterdir())}
    write_json(manifest, meta)
    staging.rename(run / "models")
    print("Exported", run / "models")
