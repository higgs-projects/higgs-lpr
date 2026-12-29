"""Pin one cohort and serialize three independent A–F studies on the Mac."""

import json
import tomllib
from contextlib import redirect_stderr, redirect_stdout
from copy import copy, deepcopy
from pathlib import Path

import cv2
import numpy as np
import torch

from training import OUTPUT, file_sha256
from training.artifacts import pin, read, verify
from training.cli import parse_args
from training.data import color
from training.data.commands import check_data
from training.data.manifest import rectification_metadata
from training.pipeline import run_metadata
from training.recipes.ablation import paired_recipes
from training.recipes.ablation.orders import index_data, make_orders
from training.recognition import INPUTS, WEIGHTS

from . import ARMS, NETWORKS, SOURCES, study_input
from .evaluation import checked, destination, evaluate, historical, recognizer, references, run_dir
from .paired import cache_ctc, fit
from .report import HISTORY, render
from .sources import experiment_sources
from .spatial_attention.province.report import result_path

HERE = Path(__file__).resolve().parent


def settings(name, net, cfg, model, recipe, *, device="mps"):
    args = parse_args(
        [
            "train",
            "--target",
            "recognition",
            "--recognizer",
            net,
            "--run",
            name,
            "--recipe",
            str(recipe),
            "--device",
            device,
            "--recognition-epochs",
            str(cfg["epochs"]),
            "--recognition-batch",
            str(cfg["batch"]),
            "--color",
        ],
        output=OUTPUT,
    )
    args.study_optimizer = model["optimizer"]
    if net == "svtr":
        run = OUTPUT / model["previous_run"]
        args.recognition_weights = run / "recognition" / WEIGHTS["svtr"].name
        verify(args.recognition_weights, read(run / "run.json")["checkpoints"]["recognition"])
    return args


def native_metadata(args, baseline):
    meta = run_metadata(args, ("recognition",), baseline["data"])
    meta["rectification"] = rectification_metadata(
        args.scenes, INPUTS[args.recognizer].size, mode=args.rectification
    )
    meta["color"] = baseline["color"]
    meta["source"] = {k: v for k, v in meta["source"].items() if not k.startswith(("checks/", "monitor/"))}
    meta["experiment_source"] = experiment_sources("ocr")
    return json.loads(json.dumps(meta, default=str))


def prepare(root, previous):
    cfg = tomllib.loads((HERE / "study.toml").read_text())
    if set(cfg) != {"training", "arms"} or set(cfg["arms"]) != set(ARMS):
        raise ValueError("Expected [training] and a recipe for every training arm in [arms]")
    models = cfg["models"] = {net: tomllib.loads((HERE / net / "study.toml").read_text()) for net in NETWORKS}
    train = cfg["training"]
    old = OUTPUT / models["cnn_ctc"]["previous_run"]
    prior = read(old / "run.json")
    predecessor = read(previous / "plan.json")
    cache = OUTPUT / predecessor["study"]["previous"]
    verify(cache / "run.json", predecessor["study"]["previous_sha256"])
    verify(cache / "cache.json", predecessor["study"]["cache_sha256"])
    older = study_input(OUTPUT, read(cache / "run.json")["study"]["previous"])
    verify(older / "run.json", read(cache / "split.json")["baseline_sha256"])
    if prior["sampling"] != read(older / "run.json")["sampling"] or prior["data"] != predecessor["data"]:
        raise ValueError("Image index does not match mixed-01")
    # The paired experiment reuses this run's cohort, including its original source selection.
    recipe = old / "recipe.toml"
    if Path(prior["args"]["recipe"]["path"]).stem != train["recipe"]:
        raise ValueError("Study recipe differs from the paired training cohort")
    verify(recipe, prior["args"]["recipe"]["sha256"])
    args = {net: settings(root.name, net, train, models[net], recipe) for net in NETWORKS}
    metas = {net: native_metadata(a, prior) for net, a in args.items()}
    for net in NETWORKS:
        meta = metas[net]
        history = read(OUTPUT / models[net]["previous_run"] / "run.json")
        if (
            history["sampling"] != prior["sampling"]
            or history["data"] != prior["data"]
            or meta["rectification"] != history["rectification"]
            or net != "svtr"
            and meta["initial"] != history["initial"]
            or meta["args"]["recipe"]["sha256"] != prior["args"]["recipe"]["sha256"]
            or meta["args"]["color_epochs"] != prior["args"]["color_epochs"]
        ):
            raise ValueError(f"Baseline drift: {net}")
    base = args["cnn_ctc"].recipe
    recipes = paired_recipes(base, cfg["arms"])
    snapshot = historical(args["cnn_ctc"], cfg, metas)
    numbers, sources, quality = index_data(cache, prior)
    cohort = len(sources)
    plan = dict(
        config=cfg,
        recipes=recipes,
        networks=list(NETWORKS),
        arms=["A", *ARMS],
        after=previous.name,
        previous_plan=file_sha256(previous / "plan.json"),
        previous_cnn=file_sha256(old / "run.json"),
        index=file_sha256(cache / "index.npz"),
        quality=file_sha256(cache / "quality.npz"),
        train=cohort,
        validation=len(numbers) - cohort,
        metadata=metas,
        baselines=snapshot,
    )
    pin(root / "plan.json", plan)
    if not (root / "orders.json").exists():
        make_orders(
            root,
            old,
            numbers[:cohort],
            sources,
            quality,
            base,
            recipes,
            train["epochs"],
        )
    orders = read(root / "orders.json")
    if orders["covered"] != cohort:
        raise ValueError("Incomplete orders")
    for arm in ARMS:
        rows = orders["arms"][arm]
        if len(rows) != train["epochs"]:
            raise ValueError("Incomplete schedule")
        for i, item in enumerate(rows, 1):
            if item["epoch"] != i or item["draws"] != prior["sampling"]["samples_per_epoch"]:
                raise ValueError("Wrong epoch or budget")
            verify(root / f"sampling/{arm}/{i}.npy", item["sha256"])
    pin(
        root / "inputs.json",
        dict(plan=file_sha256(root / "plan.json"), orders=file_sha256(root / "orders.json")),
    )
    return plan, args, numbers, orders["arms"], cache, older


def verify_previous(root, previous, plan):
    """Check every one of the 48 SpatialAttention reports before using any accelerator."""
    meta = read(previous / "run.json")
    queued = read(previous / "plan.json")
    if any(meta[k] != v for k, v in queued.items() if k != "study") or any(
        meta["study"][k] != v for k, v in queued["study"].items()
    ):
        raise ValueError("Different SpatialAttention study")
    base = plan["baselines"]["spatial_attention"]["A"]
    history = {"ClearLPR": "A", **{k[3:]: k for k in HISTORY["spatial_attention"] if k.startswith("04-")}}
    if set(meta["study"]["arms"]) != set(history) - {"ClearLPR"}:
        raise ValueError("Unexpected predecessor arms")
    for name in ("ClearLPR", "attention", "last", "full", *meta["study"]["arms"]):
        if name == "ClearLPR":
            digest = base["internal"]["sha256"]
        else:
            prefix = previous.name if name in meta["study"]["arms"] else meta["study"]["previous"]
            run = OUTPUT / f"{prefix}-{name}"
            validation = read(run / "recognition/validation.json")
            if len(validation["epochs"]) != len(meta["sampling"]["epochs"]) or not validation["selected"]:
                raise ValueError(f"Incomplete predecessor: {run.name}")
            digest = file_sha256(recognizer(run, "spatial_attention").path)
        for source in SOURCES:
            row = read(result_path(previous, name, source))
            checked(row, base[source], digest, historical_run=name == "ClearLPR")
            if name in history:
                dest = destination(root, "spatial_attention", history[name], source)
                dest.parent.mkdir(parents=True, exist_ok=True)
                pin(dest, row)


def arm_meta(root, plan, net, arm, run, orders):
    meta = deepcopy(plan["metadata"][net])
    meta["args"]["run"] = run.name
    meta["study"] = dict(
        root=root.name,
        arm=arm,
        after=plan["after"],
        inputs=read(root / "inputs.json"),
        device="mps",
        distillation=False,
        recipe=plan["recipes"][arm],
    )
    meta["sampling"] = dict(
        **plan["recipes"][arm]["sampling"],
        real=plan["train"],
        synthetic=0,
        epochs=orders[arm],
        order_dir=str(root / "sampling" / arm),
    )
    return meta


def execute(root, previous, stage, status):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    plan, args, numbers, orders, cache, older = prepare(root, previous)
    status(
        root,
        "planned",
        after=previous.name,
        networks=NETWORKS,
        covered=plan["train"],
        trainings=len(NETWORKS) * len(ARMS),
    )
    if stage == "plan":
        return
    status(root, "verifying", after=previous.name)
    verify_previous(root, previous, plan)
    cnn = args["cnn_ctc"]
    cfg = plan["config"]
    if (
        json.loads(json.dumps(check_data(cnn), default=str)) != plan["metadata"]["cnn_ctc"]["data"]
        or color.prepare(cnn.color, cnn.tasks["recognition"]) != plan["metadata"]["cnn_ctc"]["color"]
    ):
        raise ValueError("Data changed since mixed-01")
    if not torch.backends.mps.is_available() or any(a.recognition_device != "mps" for a in args.values()):
        raise RuntimeError("MPS is required")
    status(root, "preparing_crops")
    bgr, colors = cache_ctc(copy(cnn), OUTPUT / cfg["models"]["cnn_ctc"]["previous_run"], root, numbers)
    verify(cache / "rgb.npy", read(cache / "cache.json")["hashes"]["rgb.npy"])
    rgb = np.load(cache / "rgb.npy", mmap_mode="r", allow_pickle=False)
    for net, refs in references(cfg).items():
        a = args[net]
        data = (bgr if INPUTS[net].ctc else rgb, numbers, colors)
        history = plan["baselines"][net]
        evaluate(root, a, net, refs, history, status)
        for arm in ARMS:
            run = run_dir(root, net, arm)
            meta = arm_meta(root, plan, net, arm, run, orders)
            status(root, "training", network=net, arm=arm, run=run.name, device="mps")
            logfile = run.parent / f"{run.name}.log"
            with logfile.open("a", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
                fit(a, root, run, older, arm, data, meta)
            torch.mps.empty_cache()
            evaluate(root, a, net, {arm: (run, net)}, history, status)
            with logfile.open("a") as log:
                print("finished", file=log)
    summary = render(root)
    if any(set(summary[s][net]) != set(HISTORY[net]) | set(ARMS) for net in NETWORKS for s in SOURCES):
        raise ValueError("Missing final scores")
    status(root, "complete", networks=NETWORKS, trainings=len(NETWORKS) * len(ARMS))
