"""Plate recognition models for on-device inference."""

from typing import NamedTuple

from training import ALPHABET, PRETRAINED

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
    "spatial_attention": InputSpec((160, 64), 8),
    "cnn_ctc": InputSpec(ctc.SIZE, ctc.STEPS, ctc.SYMBOLS),
    "svtr": InputSpec(ctc.SIZE, 42, ctc.SYMBOLS),
    "translprnet": InputSpec((224, 224), 8),
}
WEIGHTS = {name: PRETRAINED / f"recog_{name}.pt" for name in INPUTS}
SPATIAL_ATTENTION_WEIGHTS = WEIGHTS["spatial_attention"]
CNN_CTC_WEIGHTS = WEIGHTS["cnn_ctc"]

# Upstream weights are selectable at inference time, outside training and publishing.
ONNX_RECOGNIZERS = {
    **INPUTS,
    "cnn_ctc_ref": InputSpec(ctc.SIZE, ctc.STEPS, ctc.ORIGINAL),
    "clearlpr": INPUTS["spatial_attention"],
}
TITLES = {
    "spatial_attention": "ClearLPR · 五色",
    "cnn_ctc": "CNN + CTC",
    "svtr": "SVTR-T",
    "translprnet": "TransLPRNet",
    "cnn_ctc_ref": "原版 CNN + CTC",
    "clearlpr": "原版 ClearLPR",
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
