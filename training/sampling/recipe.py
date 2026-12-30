"""Opt-in, model-independent OCR sampling recipes. No torch or model initialization here."""

import hashlib
import json
import re
import tomllib
from pathlib import Path

from training import ROOT
from training.data.library import REAL_SOURCES

DELTA_KEYS = {
    "sampling": {"max_province_share"},
    "scene": {"fraction"},
    "blur": {"probability"},
    "lighting": {"probability"},
    "special": {"characters"},
    "deformation": {"segments", "horizontal", "vertical"},
    "jitter": {"probability", "shift_pixels", "corner_pixels"},
}


def validate_delta(section, values):
    if section not in DELTA_KEYS or not isinstance(values, dict) or values.keys() != DELTA_KEYS[section]:
        raise ValueError(f"Invalid recipe section or options: {section}")
    for key, value in values.items():
        if key == "characters":
            valid = (
                isinstance(value, str)
                and value
                and len(set(value)) == len(value)
                and not any(c.isspace() for c in value)
            )
        elif key == "segments":
            valid = type(value) is int and 2 <= value <= 160
        elif type(value) not in (int, float):
            valid = False
        elif key in ("horizontal", "vertical"):
            valid = 0 <= value < 0.5
        elif key.endswith("_pixels"):
            valid = 0 <= value < 32
        else:
            valid = 0 < value <= 1
        if not valid:
            raise ValueError(f"Invalid {section}.{key}: {value!r}")


def resolve_delta(name, folder):
    """An include merges disjoint operations. Conflicts are never resolved by file order."""
    files, sections = {}, {}

    def visit(key):
        if not isinstance(key, str) or not re.fullmatch("[a-z][a-z0-9_]*", key) or key in files:
            raise ValueError(f"Invalid or repeated recipe include: {key!r}")
        raw = (folder / f"{key}.toml").read_bytes()
        files[key] = hashlib.sha256(raw).hexdigest()
        config = tomllib.loads(raw.decode())
        includes = config.pop("include", [])
        if not isinstance(includes, list) or not (includes or config):
            raise ValueError(f"Invalid recipe: {key}")
        for child in includes:
            visit(child)
        for section, values in config.items():
            validate_delta(section, values)
            if section in sections:
                raise ValueError(f"Conflicting recipe section: {section}")
            sections[section] = values

    visit(name)
    return dict(name=name, files=files, **sections)


def compose(base, delta):
    """Merge only named policy changes, keeping the data sources and epoch budget fixed."""
    recipe = dict(delta)
    recipe["dataset"] = base["dataset"].copy()
    recipe["sampling"] = {**base["sampling"], **delta.get("sampling", {})}
    for name in (
        "synthetic",
        "hard_examples",
        "scene",
        "special",
        "deformation",
        "jitter",
        "blur",
        "lighting",
    ):
        if name in base:
            if name in delta:
                raise ValueError(f"Conflicting recipe section: {name}")
            recipe[name] = base[name].copy()
    validate_recipe({k: v for k, v in recipe.items() if k not in ("files", "name")})
    return recipe


def standalone(policy):
    """Flatten a resolved policy into the restricted, single-level TOML training format."""
    config = {k: v for k, v in policy.items() if k not in ("name", "files", "sha256", "path")}
    validate_recipe(config)
    lines = []
    for section in (
        "dataset",
        "sampling",
        "synthetic",
        "hard_examples",
        "scene",
        "special",
        "deformation",
        "jitter",
        "blur",
        "lighting",
    ):
        if section in config:
            lines.append(f"[{section}]")
            for key, value in config[section].items():
                lines.append(f"{key} = {json.dumps(value, ensure_ascii=False, allow_nan=False)}")
            lines.append("")
    text = "\n".join(lines)
    if tomllib.loads(text) != config:
        raise ValueError("Incomplete recipe export")
    return text


def load_recipe(name):
    if name == "custom":
        raise ValueError("custom is test-only")
    path = Path(name).expanduser()
    if path.suffix != ".toml":
        if path.name != name or not name:
            raise ValueError("Choose a recipe name or a .toml file")
        path = ROOT / "recipes" / f"{name}.toml"
    raw = path.read_bytes()
    config = tomllib.loads(raw.decode())
    validate_recipe(config)
    return dict(config, path=str(path.resolve()), sha256=hashlib.sha256(raw).hexdigest())


def validate_recipe(config):
    allowed = {
        "dataset": {"task", "sources", "seed"},
        "sampling": {"strategy", "samples_per_epoch", "max_extra_per_number", "max_province_share"},
        "synthetic": {"source", "samples_per_epoch"},
        "hard_examples": {"recognizer", "weight"},
    }
    for group, values in config.items():
        if group != "sampling" and group in DELTA_KEYS:
            validate_delta(group, values)
            continue
        if group not in allowed or not isinstance(values, dict) or values.keys() - allowed[group]:
            raise ValueError(f"Unknown recipe section or option in [{group}]")

    data = config.get("dataset", {})
    if data.get("task") != "recognition":
        raise ValueError("Recipes require dataset.task = 'recognition'")
    sources = data.get("sources")
    if isinstance(sources, list) and "custom" in sources:
        raise ValueError("custom is test-only")
    if sources is not None and not (
        isinstance(sources, list)
        and sources
        and all(isinstance(s, str) and s.strip() for s in sources)
        and len(set(sources)) == len(sources)
        and set(sources) <= set(REAL_SOURCES)
    ):
        raise ValueError("dataset.sources must contain distinct sources from ccpd2019, ccpd2020 and crpd")
    if type(data.get("seed", 3912)) is not int or data.get("seed", 3912) < 0:
        raise ValueError("dataset.seed must be a non-negative integer")

    def positive(section, key):
        value = config[section].get(key)
        if type(value) is not int or value < 1:
            raise ValueError(f"{section}.{key} must be a positive integer")
        return value

    sampling = config.get("sampling", {})
    strategy = sampling.get("strategy")
    if strategy not in ("natural", "province_balanced"):
        raise ValueError("sampling.strategy must be natural or province_balanced")
    if strategy == "province_balanced":
        positive("sampling", "max_extra_per_number")
        share = sampling.get("max_province_share", 1)
        if type(share) not in (int, float) or not 0 < share <= 1:
            raise ValueError("sampling.max_province_share must be in (0, 1]")
    elif {"max_extra_per_number", "max_province_share"} & sampling.keys() or "hard_examples" in config:
        raise ValueError("Number caps and hard examples require province_balanced")
    if ("scene" in config or "special" in config) and strategy != "province_balanced":
        raise ValueError("Scene and special resampling require province_balanced")
    total = positive("sampling", "samples_per_epoch")
    if "synthetic" in config:
        if config["synthetic"].get("source") != "cblprd":
            raise ValueError("synthetic.source must be cblprd")
        if positive("synthetic", "samples_per_epoch") >= total:
            raise ValueError("Synthetic quota must be smaller than the epoch budget")
    if "hard_examples" in config:
        if config["hard_examples"].get("recognizer") not in ("spatial_attention", "cnn_ctc"):
            raise ValueError("Choose a published spatial_attention or cnn_ctc recognizer for hard examples")
        if positive("hard_examples", "weight") <= 1:
            raise ValueError("hard_examples.weight must exceed one")


def configure(args, parser):
    if args.recipe is not None:
        if args.action == "train" and (
            args.target == "detector"
            or args.color_only
            or args.recognition_prefix_cap
            or args.cblprd_per_type
        ):
            parser.error(
                "--recipe requires OCR and conflicts with --recognition-prefix-cap / --cblprd-per-type"
            )
        try:
            args.recipe = load_recipe(args.recipe)
        except (ValueError, OSError) as error:
            parser.error(str(error))
        if args.seed is None:
            args.seed = args.recipe["dataset"].get("seed", 3912)
        if args.seed < 0:
            parser.error("--recipe requires a non-negative seed")
        if args.recipe.get("synthetic", {}).get("source") == "cblprd":
            if args.cblprd is None:
                args.cblprd = True
        elif args.cblprd:
            parser.error("--cblprd requires synthetic.source = 'cblprd' when using --recipe")
    if args.seed is None:
        args.seed = 3912
    if args.action == "train" and not args.recipe and args.cblprd_per_type is None:
        args.cblprd_per_type = 200
