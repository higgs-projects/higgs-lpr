"""YOLO26s Pose reference paths, independent of published detector releases."""

from pathlib import Path

from training import MODELS

REFERENCE_DIR = Path("reference/we0091234/pose26")
INITIAL_WEIGHTS = MODELS / REFERENCE_DIR / "pose26.pt"
