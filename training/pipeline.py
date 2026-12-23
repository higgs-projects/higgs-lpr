"""Run independent detection and recognition jobs, publishing only complete ONNX exports."""

import json
import multiprocessing
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from importlib.metadata import version

from . import OUTPUT, PRETRAINED, ROOT, file_sha256
from .data.manifest import rectification_metadata
from .recognition import INPUTS, WEIGHTS


def initial(target, args):
    if target == "detector":
        return PRETRAINED / "detector.pt"
    return args.recognition_weights


def run_target(target, args, run):
    work = run / target
    work.mkdir()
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

        export = partial(export_recognition, recognizer=args.recognizer)

    weights = initial(target, args)
    if args.action == "train":
        if target == "detector":
            from .detector.train import train
        elif args.recognizer in ("cnn_ctc", "svtr", "translprnet"):
            from .recognition.train import train
        elif args.recognizer == "spatial_attention":
            from .recognition.spatial_attention.train import train
        else:
            raise ValueError(f"No training recipe for {args.recognizer}")
        if args.tasks:
            args = copy(args)
            args.data = args.tasks[target]
        torch.manual_seed(args.seed)
        train(args, work)
        weights = work / ("best.pt" if target == "detector" else WEIGHTS[args.recognizer].name)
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


def prepare_recognition_data(args, run, *, previous=None):
    """Filter optional recognition supplements against all splits before starting either job."""
    data = args.tasks.get("recognition", args.data)
    summary = {
        "rectification": rectification_metadata(
            args.scenes, INPUTS[args.recognizer].size, mode=args.rectification
        )
    }
    synthetic = None
    if args.recipe:
        from .recipes.sampling import prepare

        summary["sampling"] = prepare(
            args, data, run, range(1, args.recognition_epochs + 1), previous=previous
        )
        version = run / "dataset/version.json"
        if version.is_file():
            summary["custom_version"] = json.loads(version.read_bytes())["sha256"]
        if "synthetic" in args.recipe:
            synthetic = run / (args.recipe["synthetic"]["source"] + ".jsonl")
    elif holdout := getattr(args, "_test_holdout", None):
        from .data.manifest import number_id, records
        from .recipes.sampling import real_pool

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
        if excluded := getattr(args, "_color_excluded", None):
            if len(excluded) >= summary["color"]["train"]["images"]:
                raise ValueError("No colour training images left after isolation")
            summary["color_excluded"] = sorted(excluded)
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


def run_pipeline(args, data):
    targets = ("detector", "recognition") if args.target == "both" else (args.target,)
    if data and not args.tasks and "detector" in targets:
        if any(data[s].get("scenes", data[s]["images"]) == 0 for s in ("train", "val")):
            raise ValueError(
                "Detector training requires scenes in train and val. Use --target recognition for crops."
            )

    run = OUTPUT / args.run
    if run.exists():
        raise FileExistsError("Run already exists. Choose a new --run name.")
    meta = run_metadata(args, targets, data)
    run.mkdir(parents=True)
    staging = run / "staging"
    staging.mkdir()
    if args.action == "train":
        protect_custom_tests(args, meta)
    if args.action == "train" and "recognition" in targets:
        meta.update(prepare_recognition_data(args, run))
        if getattr(args, "resume_from", None):
            from .recognition.svtr.checkpoint import verify_parent

            meta["recovery"] = verify_parent(run.parent / args.resume_from, meta, args.resume_best)
    manifest = run / "run.json"
    manifest.write_text(json.dumps(meta, indent=2, default=str))

    if args.action == "train" and args.parallel:
        with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = {}
            for key in targets:
                worker = copy(args)
                if key == "detector":
                    # The recognition pool can include hundreds of MB of compressed CLPR images.
                    vars(worker).pop("_source_samples", None)
                    vars(worker).pop("_main_selection", None)
                jobs[key] = pool.submit(run_target, key, worker, run)
            checkpoints = {key: job.result() for key, job in jobs.items()}
    else:
        checkpoints = {key: run_target(key, args, run) for key in targets}

    meta["checkpoints"] = checkpoints
    meta["artifacts"] = {path.name: file_sha256(path) for path in sorted(staging.iterdir())}
    manifest.write_text(json.dumps(meta, indent=2, default=str))
    staging.rename(run / "models")
    print("Exported", run / "models")
