"""Plate recognition models for on-device inference."""

from pathlib import Path
from typing import NamedTuple

from training import ALPHABET, MODELS

from .layers import ctc


class InputSpec(NamedTuple):
    size: tuple[int, int]
    steps: int
    ctc_alphabet: str = ""

    @property
    def ctc(self):
        return bool(self.ctc_alphabet)

    @property
    def alphabet(self):
        return self.ctc_alphabet or ALPHABET

    @property
    def description(self):
        w, h = self.size
        return ctc.INPUT if self.ctc else f"RGB float32 [1,3,{h},{w}] /127.5 -1"


INPUTS = {
    "clearlpr": InputSpec((160, 64), 8),
    "cnn_ctc": InputSpec(ctc.SIZE, ctc.STEPS, ctc.SYMBOLS),
    "svtr": InputSpec(ctc.SIZE, 42, ctc.SYMBOLS),
}
REFERENCE_DIRS = {
    "cnn_ctc_ref": Path("reference/we0091234"),
    "clearlpr_ref": Path("reference/SunlifeV"),
}
CHECKPOINT_FILES = {name: f"recog_{name}.pt" for name in INPUTS}
INITIAL_WEIGHTS = {
    "cnn_ctc": MODELS / REFERENCE_DIRS["cnn_ctc_ref"] / "recog_cnn_ctc.pt",
    "clearlpr": MODELS / REFERENCE_DIRS["clearlpr_ref"] / "recog_clearlpr.pt",
}
CLEARLPR_WEIGHTS = INITIAL_WEIGHTS["clearlpr"]
CNN_CTC_WEIGHTS = INITIAL_WEIGHTS["cnn_ctc"]

# Upstream weights are selectable at inference time, outside training and publishing.
ONNX_RECOGNIZERS = {
    **INPUTS,
    "cnn_ctc_ref": InputSpec(ctc.SIZE, ctc.STEPS, ctc.ORIGINAL),
    "clearlpr_ref": INPUTS["clearlpr"],
}
TITLES = {
    "clearlpr": "ClearLPR · 五色",
    "cnn_ctc": "CNN + CTC",
    "svtr": "SVTR-T",
    "cnn_ctc_ref": "原版 CNN + CTC",
    "clearlpr_ref": "原版 ClearLPR",
}
ONNX_FILES = {name: f"recog_{name}.onnx" for name in ONNX_RECOGNIZERS}


def cpu_state(model):
    """Keep saved weights portable across training and export devices."""
    return {key: value.detach().cpu() for key, value in model.state_dict().items()}


def outcome(number, predicted):
    """Classify a whole-plate prediction without edit-distance alignment."""
    if number == predicted:
        return "ok"
    if len(number) != len(predicted):
        return "length"
    if number[1:] == predicted[1:]:
        return "prefix"
    if sum(a != b for a, b in zip(number, predicted, strict=True)) == 1:
        return "single"
    return "multiple"
