"""Pin shared inputs, select the previous validation control and execute four independent arms."""

import json
import shutil
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy

import cv2
import numpy as np
import torch

from training import MODELS, OUTPUT, file_sha256
from training.artifacts import pin, read, verify, write_json
from training.data.commands import check_data
from training.data.manifest import rectification_metadata
from training.inference import RecognitionModel
from training.pipeline import run_metadata
from training.recognition.export import export

from ... import study_input
from ...scoring import protocol, score
from ...sources import experiment_sources
from ..ablation import BEST
from ..report import SOURCES, observation
from ..study import settings
from ..vision.cache import SIZE
from ..vision.study import prepare
from ..vision.train import ARMS as PREVIOUS
from ..vision.train import initial_model, predict, validation_rows
from .report import render, result_path
from .train import ARMS, train_arm


def plan(args, root, cache, reference):
    previous = read(cache / "run.json")
    older = study_input(OUTPUT, previous["study"]["previous"])
    # Reuse only fully prepared, read-only cache files. Never rebuild a predecessor.
    for name in ("split.json", "orders.json", "cache.json", "index.npz", "rgb.npy", "quality.npz"):
        if not (cache / name).is_file():
            raise FileNotFoundError(cache / name)
    index, orders = prepare(args, cache, older)
    if orders != previous["sampling"]:
        raise ValueError("Predecessor sampling changed")
    covered = np.zeros(np.count_nonzero(index["split"] == "train"), dtype=bool)
    for epoch, item in enumerate(orders["epochs"], 1):
        ids = np.load(cache / "sampling" / f"{epoch}.npy", allow_pickle=False)
        if item["epoch"] != epoch or len(ids) != item["draws"] or ids.min() < 0 or ids.max() >= len(covered):
            raise ValueError("Invalid sampling order")
        covered[ids] = True
    if not covered.all() or len(covered) != orders["covered"]:
        raise ValueError("Incomplete training coverage")
    meta = run_metadata(args, ("recognition",), previous["data"])
    meta["rectification"] = rectification_metadata(args.scenes, SIZE, mode=args.rectification)
    meta = json.loads(json.dumps(meta, default=str))
    meta["args"]["action"] = "prepare"
    meta["source"] = {k: v for k, v in meta["source"].items() if not k.startswith(("checks/", "monitor/"))}
    for key in ("initial", "rectification", "uv_lock_sha256", "packages", "python"):
        if meta[key] != previous[key]:
            raise ValueError(f"Changed {key} since {cache.name}")
    if meta["args"] != dict(previous["args"], run=root.name) or any(
        meta["source"].get(k) != v for k, v in previous["source"].items()
    ):
        raise ValueError("Unmatched previous training settings or sources")
    meta["experiment_source"] = experiment_sources("province")
    if any(meta["experiment_source"].get(k) != v for k, v in previous.get("experiment_source", {}).items()):
        raise ValueError("Changed visual study source")
    meta["sampling"] = orders
    meta["study"] = dict(
        previous=cache.name,
        previous_sha256=file_sha256(cache / "run.json"),
        cache_sha256=file_sha256(cache / "cache.json"),
        color_checkpoint=previous["study"]["color_checkpoint"],
        arms=ARMS,
        frozen_batch_norm=True,
        distillation=False,
        ctc=False,
        reference=str(reference),
        selection="maximum validation score of selected epochs; first on tie",
    )
    pin(root / "plan.json", meta)
    return meta, older, index


def select_control(paths, orders):
    """Freeze the unfreezing recipe before reading any test result."""
    scores = {}
    for name in PREVIOUS:
        report = read(paths[name] / "recognition/validation.json")
        rows = report["epochs"]
        if (
            report["arm"] != name
            or len(rows) != len(orders)
            or any(
                r["epoch"] != i or r["trained"] != o["draws"] or not np.isfinite(r["score"])
                for i, (r, o) in enumerate(zip(rows, orders, strict=True), 1)
            )
        ):
            raise ValueError(f"Incomplete validation: {name}")
        best = max(rows, key=lambda r: r["score"])
        if best["epoch"] != report["selected"]:
            raise ValueError(f"Unexpected selection: {name}")
        scores[name] = dict(epoch=best["epoch"], score=best["score"])
    return max(scores, key=lambda name: scores[name]["score"]), scores


def baselines(args, meta, paths):
    """All previous arms and the reference must have complete, matching evaluations."""
    specs, totals = {}, {}
    for source in SOURCES:
        specs[source] = protocol(args, source, meta)
        totals[source] = {}
        identity = None
        for name, run in paths.items():
            key, counts = observation(run, source, reference=name == "ClearLPR")
            spec = specs[source]
            expected = (
                (spec["test"], spec["rectification"]["mode"], spec["rectification"]["scene_manifests"])
                if source == "internal"
                else tuple(spec[k] for k in ("split", "index_sha256", "geometry", "ptn_sha256"))
            )
            if key[0] != expected or (identity is not None and key != identity):
                raise ValueError(f"Different evaluation protocol: {name}/{source}")
            identity = key
            totals[source][name] = (counts["plates"], counts["exact"])
    return specs, totals


def initialize(args, cache, older, index):
    data = read(cache / "cache.json")
    verify(cache / "split.json", data["split"])
    for key in ("rgb.npy", "quality.npz"):
        verify(cache / key, data["hashes"][key])
    images = np.load(cache / "rgb.npy", mmap_mode="r", allow_pickle=False)
    with np.load(cache / "quality.npz", allow_pickle=False) as archive:
        quality = dict(archive)
    if args.recognition_device != "mps" or not torch.backends.mps.is_available():
        raise RuntimeError("This full study requires MPS")
    model = initial_model(args, older)
    reference = predict(model, images, validation_rows(index), args.recognition_batch)
    return quality, images, reference


def fit(args, cache, older, arm, run, index, meta, prepared):
    meta = deepcopy(meta)
    meta["args"].update(action="train", run=run.name, color=False)
    meta["study"].update(arm=arm, cache=cache.name)
    folder, manifest = run / "recognition", run / "run.json"
    staging, models = run / "staging", run / "models"
    folder.mkdir(parents=True, exist_ok=True)
    if manifest.exists():
        saved = read(manifest)
        if any(saved[k] != v for k, v in meta.items()):
            raise ValueError(f"Experiment changed: {run}")
        if "artifacts" in saved:
            verify(folder / BEST, saved["checkpoints"]["recognition"])
            for name, digest in saved["artifacts"].items():
                verify((models if models.exists() else staging) / name, digest)
            if not models.exists():
                staging.rename(models)
            return
    else:
        shutil.copyfile(args.recipe["path"], run / "recipe.toml")
        write_json(manifest, meta)
    model = initial_model(args, older)
    train_arm(args, cache, folder, model, meta["study"]["control"], arm, index, *prepared)
    staging.mkdir(exist_ok=True)
    export(folder / BEST, staging, recognizer=args.recognizer)
    meta["checkpoints"] = {"recognition": file_sha256(folder / BEST)}
    meta["artifacts"] = {p.name: file_sha256(p) for p in staging.iterdir()}
    write_json(manifest, meta)
    staging.rename(models)
    print("Exported", run.name, flush=True)


def model_for(name, run):
    reference = name == "ClearLPR"
    folder = MODELS if reference else run / "models"
    model = RecognitionModel(folder, recognizer="clearlpr" if reference else "spatial_attention", threads=1)
    if model.size != SIZE or model.ctc:
        raise ValueError("Expected the 160 x 64 single-model protocol")
    return model


def evaluate(args, root, arm, paths, specs, totals, control, status):
    models = {name: model_for(name, run) for name, run in paths.items()}
    digests = {name: file_sha256(m.path) for name, m in models.items()}
    for source in ("clpd", "crpd", "ccpd2020", "cblprd", "ccpd2019", "internal"):
        spec = specs[source]
        status(root, "evaluating", arm=arm, source=source)
        files = {name: result_path(root, name, source) for name in paths}
        missing = {name: models[name] for name, p in files.items() if not p.exists()}
        results = score(args, "spatial_attention", source, spec, missing) if missing else {}
        for name, path in files.items():
            row = results[name] if name in missing else read(path)
            counts = row["total"]
            if (
                row["limited"]
                or row["recognition_sha256"] != digests[name]
                or any(row[k] != v for k, v in spec.items())
                or counts["plates"] != totals[source]["ClearLPR"][0]
            ):
                raise ValueError(f"Unmatched evaluation: {name}/{source}")
            if name != arm and (counts["plates"], counts["exact"]) != totals[source][name]:
                raise ValueError(f"Historical replay mismatch: {name}/{source}")
            if name in missing:
                if name == arm and source == "internal":
                    row["artifacts"] = read(paths[arm] / "run.json")["artifacts"]
                path.parent.mkdir(exist_ok=True, parents=True)
                write_json(path, row)
        render(root, control)


def execute(root, cache, reference, stage, status):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    args = settings(root.name)
    meta, older, index = plan(args, root, cache, reference)
    status(root, "planned", after=cache.name, covered=meta["sampling"]["covered"], arms=list(ARMS))
    if stage == "plan":
        return
    paths = {"ClearLPR": reference, **{name: cache.with_name(f"{cache.name}-{name}") for name in PREVIOUS}}
    control, scores = select_control(paths, meta["sampling"]["epochs"])
    status(root, "verifying", control=control)
    if json.loads(json.dumps(check_data(args), default=str)) != meta["data"]:
        raise ValueError("Data changed since predecessor")
    specs, totals = baselines(args, meta, paths)
    meta["study"].update(control=control, validation=scores)
    pin(root / "run.json", meta)
    prepared = initialize(args, cache, older, index)
    for arm in ARMS:
        run = root.with_name(f"{root.name}-{arm}")
        status(root, "training", arm=arm, control=control, device=args.recognition_device)
        with (
            (run.parent / f"{run.name}.log").open("a", buffering=1) as log,
            redirect_stdout(log),
            redirect_stderr(log),
        ):
            fit(args, cache, older, arm, run, index, meta, prepared)
        torch.mps.empty_cache()
        evaluate(args, root, arm, {**paths, arm: run}, specs, totals, control, status)
        with (run.parent / f"{run.name}.log").open("a") as log:
            print("finished", file=log)
    status(root, "complete", control=control)
