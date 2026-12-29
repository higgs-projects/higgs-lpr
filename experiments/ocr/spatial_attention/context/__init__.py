"""Paired SlotContextBlock experiments using the public-only mixed recipe."""

import tomllib
from pathlib import Path

from experiments.ocr.study import settings
from training import OUTPUT

CONFIG = tomllib.loads(Path(__file__).with_name("study.toml").read_text())
ROOT = OUTPUT / CONFIG["name"]
ARMS = CONFIG["arms"]


def arguments(device="mps"):
    return settings(
        ROOT.name,
        "spatial_attention",
        CONFIG,
        {"optimizer": {"unfreeze": "full"}},
        CONFIG["recipe"],
        device=device,
    )


def optimizer(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    lr = {"frozen": 0.0, "slow": CONFIG["slow_lr"]}.get(arm, 1e-5)
    return dict(unfreeze="full", context_lr=lr, prefix=arm if arm in ("isolated", "gated") else None)
