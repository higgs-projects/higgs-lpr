"""Resolve a single training profile through the regular trainer. Never publish here."""

import hashlib
import json
import tomllib
from pathlib import Path

from . import ROOT
from .artifacts import read, write_json
from .cli import parse_args
from .data.commands import check_data
from .data.paths import settings, task_keys
from .evaluation import protocol, read_plate
from .evaluation.progress import EvaluationProgress

OPTIONS = {
    "recognizer": ("recognizer", str),
    "recipe": ("recipe", str),
    "device": ("device", str),
    "epochs": ("recognition-epochs", int),
    "batch": ("recognition-batch", int),
    "color_epochs": ("color-epochs", int),
    "seed": ("seed", int),
    "weights": ("recognition-weights", str),
    "width": ("recognition-width", int),
    "clearlpr_aux_ctc": ("clearlpr-aux-ctc", bool),
    "svtr_upstream": ("svtr-upstream", bool),
    "svtr_guidance": ("svtr-guidance", bool),
    "full_network": ("full-network", bool),
    "learning_rate": ("learning-rate", float),
    "prefer_earlier": ("prefer-earlier", bool),
    "ctc_scratch": ("ctc-scratch", bool),
    "ctc_upstream": ("ctc-upstream", bool),
}


def dataset_options(opts):
    options = []
    for key in ("root", "config"):
        if value := getattr(opts, key):
            options.extend(["--" + key, str(value)])
    return options


def resolve(opts, output):
    args, raw = load_profile(
        opts.profile, opts.run, output, device=opts.device, dataset=dataset_options(opts)
    )
    args.formal = dict(
        profile=Path(opts.profile).with_suffix(".toml").name,
        sha256=hashlib.sha256(raw).hexdigest(),
        score_set=opts.score_set,
    )
    return args, raw


def load_profile(profile, run, output, *, device=None, dataset=()):
    """Resolve a training profile without triggering evaluation, acceptance or publication."""
    path = Path(profile).expanduser()
    if path.suffix != ".toml":
        if path.name != str(profile) or not path.name:
            raise ValueError("Specify a profile name or a TOML file")
        path = ROOT / "configs" / (path.name + ".toml")
    raw = path.read_bytes()
    config = tomllib.loads(raw.decode())
    missing = {"recognizer", "recipe", "device", "epochs", "batch"} - config.keys()
    unknown = config.keys() - OPTIONS.keys()
    if missing or unknown:
        raise ValueError(f"Invalid training profile: missing {sorted(missing)}, unknown {sorted(unknown)}")
    argv = ["train", "--target", "recognition", "--run", run, *dataset]
    for key, value in config.items():
        option, kind = OPTIONS[key]
        if type(value) is not kind or (kind is str and not value.strip()):
            raise ValueError(f"Invalid {key} in {path}")
        if key == "device" and device:
            value = device
        if key == "weights" or (key == "recipe" and value.endswith(".toml")):
            value = (path.parent / Path(value).expanduser()).resolve()
        if kind is bool:
            if value:
                argv.append("--" + option)
        else:
            argv.extend(["--" + option, str(value)])
    if "color_epochs" in config:
        argv.append("--color")
    args = parse_args(argv, output=output)
    return args, raw


def measure(folder, opts, root, roles):
    """Resume expensive measurements without replacing existing evidence."""
    from .acceptance import SOURCES, reference_for
    from .benchmark import benchmark
    from .evaluate import evaluate

    args = parse_args(["evaluate", "--run", folder.name, *dataset_options(opts)], output=folder.parent)
    meta = read(folder / "run.json")
    if not meta.get("data") or not meta.get("artifacts") or not meta.get("checkpoints"):
        raise ValueError("Expected a completed training run with a held-out split")
    summary = None
    if not (folder / "test.json").is_file():
        print("Checking internal test data", flush=True)
        summary = check_data(args)
        evaluate(folder, args.data, summary, tasks=args.tasks, scenes=args.scenes)
    if "recognition" not in roles:
        return
    net = meta["args"]["recognizer"]
    directory = folder / "benchmarks/v2"
    directory.mkdir(parents=True, exist_ok=True)
    for key in SOURCES:
        path = directory / f"{key}.province.json"
        if not path.is_file():
            print("Evaluating", key, flush=True)
            result = benchmark(
                root,
                key,
                folder / "models",
                recognizer=net,
                by_province=True,
                on_progress=EvaluationProgress(folder, key),
            )
            write_json(path, result)

    path = directory / "reference.json"
    if path.is_file():
        return
    from collections import Counter

    from . import MODELS, file_sha256
    from .data.manifest import samples
    from .inference import RecognitionModel
    from .recognition.sequence_metrics import sequence_counts

    name, _ = reference_for(net)
    model = RecognitionModel(MODELS, recognizer=name, threads=1)
    print("Evaluating internal reference", name, flush=True)
    summary = summary or check_data(args)
    if task_keys(meta["data"]) != summary:
        raise ValueError("Split changed since training")
    data = args.tasks.get("recognition", args.data)
    counts = Counter()
    progress = EvaluationProgress(folder, "reference")
    budget = summary.get("recognition", summary)["test"]["plates"]
    for item in samples(data, "test", scenes=args.scenes, rectification=args.rectification):
        prediction, _, _ = read_plate(model, item.read(model.size), item.double_row)
        counts["plates"] += 1
        sequence_counts(counts, item.number, prediction)
        progress(counts["plates"], counts["repeat_exact"] + counts["no_repeat_exact"], budget)
    write_json(
        path,
        dict(
            evaluation=protocol({}),
            recognizer=name,
            sha256=file_sha256(model.path),
            test=summary.get("recognition", summary)["test"],
            mode=args.rectification,
            counts=counts,
        ),
    )


def run(opts, output):
    folder = output / opts.run
    if opts.action == "formal":
        args, raw = resolve(opts, output)
        if opts.plan:
            plan = vars(args).copy()
            if args.ctc_upstream:
                plan["recipe"] = dict(args.recipe, sampling=dict(strategy="natural", samples_per_epoch="all"))
            plan["stages"] = ["ocr", "color", "export"] if args.color else ["ocr", "export"]
            if args.color:
                plan["color_data_present"] = all(
                    (args.color / split / "labels.jsonl").is_file() for split in ("train", "val")
                )
            print(json.dumps(plan, default=str, ensure_ascii=False, indent=2))
            return

    from .acceptance import accept, targets

    if opts.action == "formal":
        from .evaluation.audit import audit
        from .pipeline import run_pipeline

        root = settings(opts.config, root=opts.root).root
        limits = audit(root, [args.recognizer])
        for key, row in limits.items():
            bound = row["models"][args.recognizer][opts.score_set]
            print(key, opts.score_set, bound, flush=True)
            if not bound["reachable"]:
                raise ValueError(
                    f"{key}: 99.5% unreachable for {opts.score_set}. Check training.evaluation before formal training."
                )
        args.formal["audit"] = limits

        run_pipeline(args, check_data(args), output=output)
        (folder / "formal.toml").write_bytes(raw)
    roles = targets(read(folder / "run.json"), getattr(opts, "target", None))
    root = settings(opts.config, root=opts.root).root
    if opts.action == "formal" or opts.measure:
        measure(folder, opts, root, roles)
    report = accept(folder, roles, root, score_set=opts.score_set)
    if report["status"] == "failed":
        raise SystemExit(1)
