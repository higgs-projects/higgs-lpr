"""Record the experiment code used in addition to the standard training manifest."""

import tomllib
from pathlib import Path

from training import file_sha256

ROOT = Path(__file__).resolve().parent


def experiment_sources(stage):
    """Include earlier phases that supply the current study's caches and scoring."""
    folders = {
        "heads": ("spatial_attention",),
        "vision": ("spatial_attention", "spatial_attention/vision"),
        "province": ("spatial_attention", "spatial_attention/vision", "spatial_attention/province"),
        "ocr": ("spatial_attention", "spatial_attention/vision", "spatial_attention/province", "."),
    }
    files = {ROOT / "__init__.py", ROOT / "sources.py"}
    if stage != "heads":
        files.update((ROOT / "snapshots.py", ROOT / "inputs.py"))
    if stage == "province":
        files.add(ROOT / "scoring.py")
    for folder in folders[stage]:
        files.update((ROOT / folder).glob("*.py"))
    if stage == "ocr":
        from . import NETWORKS

        files.update(ROOT / net / "study.toml" for net in NETWORKS)
    if stage in ("province", "ocr"):
        from .recipe import resolve

        # Both stages import the province arms. Pin only the recipes they actually load.
        files.add(ROOT / "recipe.py")
        names = {"crop_jitter"}
        if stage == "ocr":
            names.update(tomllib.loads((ROOT / "study.toml").read_text())["arms"].values())
        for name in names:
            files.update(ROOT / f"recipes/{key}.toml" for key in resolve(name)["files"])
    return {p.relative_to(ROOT).as_posix(): file_sha256(p) for p in sorted(files)}
