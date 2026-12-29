"""Paired quality audit on frozen OCR-05 models, independent of training."""

from training import OUTPUT
from training.data.paths import settings

ROOT = settings().root
OUT = OUTPUT / "ocr-05/quality"
BASE = OUTPUT / "ocr-05/module-swap"
SOURCES = ("clpd", "crpd", "ccpd2020", "ccpd2019", "cblprd")
MODELS = ("cnn_ctc", "spatial_attention", "svtr", "cnn_ctc_ref", "clearlpr")
