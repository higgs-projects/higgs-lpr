"""Opt-in, model-independent OCR sampling recipes. No torch or model initialization here."""

import hashlib
import tomllib
from pathlib import Path

from training import ROOT
from training.data.library import REAL_SOURCES

OPTIONAL_SECTIONS = {
    "openits": {"province_alpha", "max_per_number"},
    "province_color": {"alpha"},
    "stages": {"first_ratio", "first_group_alpha", "second_group_alpha", "rare_alpha", "double_row_boost"},
    "province_cutmix": {"probability", "close_last_epochs"},
    "blur": {"probability"},
    "lighting": {"probability"},
    "photometric": {"probability"},
    "noise_sharpen": {"probability"},
    "deformation": {"segments", "horizontal", "vertical"},
    "jitter": {"probability", "shift_pixels", "corner_pixels"},
}


def validate_section(section, values):
    if not isinstance(values, dict) or values.keys() != OPTIONAL_SECTIONS[section]:
        raise ValueError(f"Invalid recipe section or options: {section}")
    for key, value in values.items():
        if key == "close_last_epochs":
            valid = type(value) is int and value >= 0
        elif key == "max_per_number":
            valid = type(value) is int and value > 0
        elif key == "segments":
            valid = type(value) is int and 2 <= value <= 160
        elif type(value) not in (int, float):
            valid = False
        elif key == "double_row_boost":
            valid = 1 <= value < float("inf")
        elif key.endswith("_alpha"):
            valid = 0 <= value <= 1
        elif key == "first_ratio":
            valid = 0 < value < 1
        elif key in ("horizontal", "vertical"):
            valid = 0 <= value < 0.5
        elif key.endswith("_pixels"):
            valid = 0 <= value < 32
        else:
            valid = 0 < value <= 1
        if not valid:
            raise ValueError(f"Invalid {section}.{key}: {value!r}")


def preset_names():
    return sorted(path.stem for path in (ROOT / "recipes").glob("*.toml") if path.is_file())


def load_recipe(name):
    if name == "custom":
        raise ValueError("custom is test-only")
    path = Path(name).expanduser()
    if path.suffix != ".toml":
        presets = preset_names()
        if name not in presets:
            raise ValueError(f"Unknown recipe {name!r}. Choose {', '.join(presets)} or a .toml file")
        path = ROOT / "recipes" / f"{name}.toml"
    raw = path.read_bytes()
    config = tomllib.loads(raw.decode())
    validate_recipe(config)
    return dict(config, path=str(path.resolve()), sha256=hashlib.sha256(raw).hexdigest())


def validate_recipe(config):
    allowed = {
        "dataset": {"task", "sources", "seed"},
        "sampling": {"strategy", "samples_per_epoch"},
        "synthetic": {"source", "samples_per_epoch"},
    }
    for group, values in config.items():
        if group in OPTIONAL_SECTIONS:
            validate_section(group, values)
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
        value = config.get(section, {}).get(key)
        if type(value) is not int or value < 1:
            raise ValueError(f"{section}.{key} must be a positive integer")
        return value

    sampling = config.get("sampling", {})
    strategy = sampling.get("strategy")
    if "openits" in config and strategy != "source_balanced":
        raise ValueError("OpenITS requires source_balanced")
    total = positive("sampling", "samples_per_epoch")
    if strategy == "natural":
        if {"synthetic", "stages", "province_cutmix", "province_color"} & config.keys():
            raise ValueError(
                "Synthetic data, stages, joint balancing and province CutMix require source_balanced"
            )
    elif strategy == "source_balanced":
        if config.get("synthetic", {}).get("source") != "cblprd":
            raise ValueError("synthetic.source must be cblprd")
        if "stages" not in config or positive("synthetic", "samples_per_epoch") * 2 != total:
            raise ValueError("source_balanced requires stages and a 50% CBLPRD quota")
    else:
        raise ValueError("sampling.strategy must be natural or source_balanced")


def configure(args, parser):
    if args.ctc_upstream and not getattr(args, "color_only", False) and not args.recipe:
        args.recipe = "baseline"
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
        if args.action == "sample" and "stages" in args.recipe and args.epoch > args.recognition_epochs:
            parser.error("--epoch exceeds --recognition-epochs")
        if args.seed is None:
            args.seed = args.recipe["dataset"].get("seed", 3912)
        if args.seed < 0:
            parser.error("--recipe requires a non-negative seed")
        if args.recipe.get("synthetic", {}).get("source") == "cblprd":
            if args.cblprd is None:
                args.cblprd = True
        elif args.cblprd:
            parser.error("--cblprd requires synthetic.source = 'cblprd' when using --recipe")
    if args.ctc_upstream and (args.cblprd or (args.recipe and args.recipe.keys() & OPTIONAL_SECTIONS.keys())):
        parser.error("--ctc-upstream requires a natural, unaugmented manifest without synthetic samples")
    if args.seed is None:
        args.seed = 3912
    if args.action == "train" and not args.recipe and args.cblprd_per_type is None:
        args.cblprd_per_type = 200
