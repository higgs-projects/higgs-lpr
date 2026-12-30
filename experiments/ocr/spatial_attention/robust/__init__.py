"""Matched full-pool SpatialAttention robustness study."""

import tomllib
from pathlib import Path

from experiments.ocr.study import settings
from training import OUTPUT

CONFIG = tomllib.loads(Path(__file__).with_name("study.toml").read_text())
ROOT = OUTPUT / CONFIG["name"]
ARMS = CONFIG["arms"]


def arguments():
    return settings(
        ROOT.name,
        "spatial_attention",
        CONFIG,
        {"optimizer": {"unfreeze": "full"}},
        CONFIG["recipe"],
        device="cuda",
    )
