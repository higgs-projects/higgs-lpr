"""Resolve named changes to a shared OCR recipe without importing a training backend."""

import hashlib
import re
import tomllib
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
KEYS = {
    "sampling": {"max_province_share"},
    "scene": {"fraction"},
    "special": {"characters"},
    "deformation": {"segments", "horizontal", "vertical"},
    "jitter": {"probability", "shift_pixels", "corner_pixels"},
}


def validate(section, values):
    if section not in KEYS or not isinstance(values, dict) or values.keys() != KEYS[section]:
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


def resolve(name, folder=FOLDER):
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
            validate(section, values)
            if section in sections:
                raise ValueError(f"Conflicting recipe section: {section}")
            sections[section] = values

    visit(name)
    return dict(name=name, files=files, **sections)


def paired_recipes(base, arms):
    """All arms use the baseline pool and budget. Only the order and training pixels may differ."""
    if base["sampling"]["strategy"] != "province_balanced" or "synthetic" in base or "hard_examples" in base:
        raise ValueError("Paired studies require a real, province-balanced base recipe")
    if "max_province_share" not in base["sampling"]:
        raise ValueError("Paired studies require a base recipe with a province cap")
    recipes = {}
    for arm, name in arms.items():
        recipe = resolve(name)
        if "jitter" in recipe:
            raise ValueError("Crop jitter belongs to the SpatialAttention province study")
        recipe["dataset"] = base["dataset"].copy()
        recipe["sampling"] = {**base["sampling"], **recipe.get("sampling", {})}
        recipes[arm] = recipe
    return recipes
