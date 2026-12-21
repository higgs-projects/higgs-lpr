"""Offline demos share the original CCPD-Green scene. Only explicit crop mode uses its annotation."""

from pathlib import Path

SAMPLE = Path(__file__).resolve().parent / "samples/ccpd-green.jpg"
SAMPLE_CORNERS = ((181, 512), (516, 513), (507, 606), (178, 613))
