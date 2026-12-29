"""Resolve shared task manifests and standalone datasets for training and evaluation."""

import json
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

from training import OUTPUT, ROOT

SPLITS = ("train", "val", "test")
DEFAULT_CONFIG = ROOT / "datasets.toml"
TASKS = {"detector", "recognition", "color", "cblprd", "clpr", "glpd", "custom"}


def task_name(name):
    """Normalize legacy task names and task/split/source keys when reading metadata."""
    task, separator, rest = name.partition("/")
    return "recognition" + separator + rest if task == "reader" else name


def task_keys(mapping):
    normalized = {task_name(key): value for key, value in mapping.items()}
    if len(normalized) != len(mapping):
        raise ValueError("Specify only one recognition task")
    return normalized


def resolve(value, relative_to):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("Expected a non-empty dataset path")
    return (relative_to / Path(value).expanduser()).resolve()


@dataclass(frozen=True)
class Paths:
    root: Path
    dataset: Path
    splits: dict[str, Path]
    tasks: dict[str, Path]


def settings(config=None, *, root=None, data=None, overrides=None):
    """CLI > environment > TOML. An explicit --data starts a standalone layout."""
    file = resolve(config or os.getenv("PLATE_CONFIG", DEFAULT_CONFIG), Path.cwd())
    with file.open("rb") as stream:
        raw = tomllib.load(stream)
    for section, allowed in (
        (None, {"root", "tasks", "dataset", "splits"}),
        ("tasks", TASKS),
        ("splits", SPLITS),
    ):
        values = raw if section is None else raw.get(section, {})
        if not isinstance(values, dict) or set(values).difference(allowed):
            raise ValueError(f"Invalid dataset configuration in {file}, section {section or 'root'}")

    base = root or os.getenv("PLATE_ROOT")
    base = resolve(base, Path.cwd()) if base else resolve(raw.get("root", "."), file.parent)
    tasks = {key: resolve(path, base) for key, path in raw.get("tasks", {}).items()}
    # Older libraries and freshly built source indexes may predate the manifest links.
    if file == DEFAULT_CONFIG:
        for source in ("clpr", "custom"):
            entry = base / "manifests/recognition" / source
            if not entry.exists() and not entry.is_symlink():
                tasks[source] = base / "datasets" / source
    if tasks and not {"detector", "recognition"} <= tasks.keys():
        raise ValueError("Configure both tasks.detector and tasks.recognition")
    if len(set(tasks.values())) != len(tasks):
        raise ValueError("Each task requires a separate dataset")
    if file == DEFAULT_CONFIG and (base / "metadata/release.json").is_file():
        # A fresh build from the five official ZIPs may lack local supplements.
        for key in ("color", "cblprd", "clpr", "glpd", "custom"):
            if key in tasks and not tasks[key].exists():
                del tasks[key]

    dataset = resolve(data, Path.cwd()) if data else resolve(raw.get("dataset", "."), base)
    splits = {}
    for split in SPLITS:
        value = (overrides or {}).get(split)
        if not data:
            value = value or os.getenv(f"PLATE_{split.upper()}_DIR")
        default = split if data else raw.get("splits", {}).get(split, split)
        splits[split] = resolve(value, Path.cwd()) if value else resolve(default, dataset)
    for name, path in splits.items():
        if any(path.is_relative_to(other) for k, other in splits.items() if k != name):
            raise ValueError("train, val and test directories must be separate, without nesting")
    return Paths(base, dataset, splits, tasks)


def split_dir(data, split):
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    return data[split] if isinstance(data, dict) else Path(data) / split


def scene_folders(data, detector=None):
    """Resolve matching scene splits without adding a detector training target."""
    if detector is not None:
        return {s: split_dir(detector, s) for s in SPLITS}
    splits = data.keys() if isinstance(data, dict) else SPLITS
    return {s: split_dir(data, s).parent.parent / "detection" / s for s in splits}


def add_options(p, command):
    p.add_argument("--config", type=Path, help="TOML paths file (default: training/datasets.toml)")
    p.add_argument("--root", type=Path, help="shared library root")
    p.add_argument("--data", type=Path, help="standalone dataset with train, val and test directories")
    for split in SPLITS:
        p.add_argument(f"--{split}-dir", type=Path, help=f"override {split} directory")
    if command in ("paths", "check"):
        p.add_argument(
            "--source", choices=("detection", "recognition", "color", "cblprd", "clpr", "glpd", "custom")
        )


def configure(args, parser, *, output=None):
    opts = vars(args)
    changes = {s: opts.pop(f"{s}_dir") for s in SPLITS}
    paths = settings(opts.pop("config"), root=opts.pop("root"), data=args.data, overrides=changes)
    source = getattr(args, "source", None)
    if args.action in ("paths", "check"):
        args.paths = paths
    if args.action in ("train", "sample"):
        supplements = ("color", "cblprd") if args.action == "train" else ("cblprd",)
        for key in supplements:
            value = getattr(args, key)
            if value is True or (key == "color" and args.color_only and not value):
                if key not in paths.tasks:
                    parser.error(f"Configure tasks.{key} or specify --{key} PATH")
                setattr(args, key, paths.tasks[key])
            elif value:
                setattr(args, key, value.expanduser().resolve())

    args.tasks = {}
    standalone = (
        args.data
        or not paths.tasks
        or any(changes.values())
        or any(os.getenv(f"PLATE_{s.upper()}_DIR") for s in SPLITS)
    )
    args.data = paths.splits
    if args.action == "evaluate":
        meta = json.loads(((output or OUTPUT) / args.run / "run.json").read_bytes())
        # Jobs predating this field projected to 160 x 64 before resizing.
        args.rectification = meta.get("rectification", {}).get("mode", "crop")
        standalone = standalone or "train" in (meta["data"] or {})
    if args.action in ("check", "train", "sample", "evaluate"):
        args.scenes = None
        if getattr(args, "target", None) != "detector" and source in (None, "recognition"):
            args.scenes = scene_folders(args.data, None if standalone else paths.tasks["detector"])
    if args.action in ("train", "sample") and "custom" in paths.tasks:
        custom = paths.tasks["custom"]
        inputs = [paths.splits[k] for k in ("train", "val")] if standalone else [
            paths.tasks[k] for k in ("detector", "recognition")
        ]
        inputs.extend(p for p in (getattr(args, "color", None), args.cblprd) if p)
        if any(path.resolve().is_relative_to(custom) for path in inputs):
            parser.error("custom is test-only")
        if standalone and custom.is_dir():
            if args.recipe:
                args.holdouts = {"custom": custom}
            else:
                args.custom_tests = custom
    if standalone:
        if source:
            parser.error("--source selects a configured task and cannot override standalone splits")
        if getattr(args, "recipe", None) and args.recipe.get("synthetic", {}).get("source") == "glpd":
            parser.error("Use --root for the GLPD archive and index")
        return

    if args.action == "train" and (not args.recipe or args.target != "recognition"):
        if "custom" in paths.tasks and paths.tasks["custom"].is_dir():
            args.custom_tests = paths.tasks["custom"]

    if args.action in ("train", "sample") and args.recipe:
        selected = set(args.recipe["dataset"].get("sources", []))
        if args.recipe.get("synthetic", {}).get("source") == "glpd":
            selected.add("glpd")
        args.library_root = paths.root
        args.color_data = paths.tasks.get("color")
        args.holdouts = {
            key: path
            for key, path in paths.tasks.items()
            if key in ("clpr", "custom", "cblprd") and path.is_dir()
        }
        for name in ("clpr", "glpd"):
            if name not in selected:
                continue
            if name not in paths.tasks:
                parser.error(f"Set tasks.{name} to the {name} dataset directory")
            setattr(args, name, paths.tasks[name])

    keys = ("detector", "recognition")
    if args.action == "sample":
        keys = ("recognition",)
    elif args.action == "train":
        if args.target != "both":
            keys = (args.target,)
    elif args.action == "evaluate":
        keys = tuple(task_name(k) for k in meta["checkpoints"])
    else:
        if source:
            keys = ("detector" if source == "detection" else source,)
            if keys[0] not in paths.tasks:
                parser.error(f"No {source} dataset configured")
        if source in (None, "recognition") and "color" in paths.tasks:
            keys += ("color",)
    args.tasks = {key: paths.tasks[key] for key in keys}
    args.data = None
