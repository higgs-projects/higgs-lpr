"""Record the experiment code used in addition to the standard training manifest."""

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
        files.add(ROOT / "snapshots.py")
    if stage == "province":
        files.add(ROOT / "scoring.py")
    for folder in folders[stage]:
        files.update((ROOT / folder).glob("*.py"))
    if stage == "ocr":
        from . import NETWORKS

        files.update(ROOT / net / "study.toml" for net in NETWORKS)
    return {p.relative_to(ROOT).as_posix(): file_sha256(p) for p in sorted(files)}
