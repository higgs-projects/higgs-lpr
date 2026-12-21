"""Plate recognition models for on-device inference and teacher research."""

from typing import NamedTuple

from training import ALPHABET, PRETRAINED

from .layers import ctc


class InputSpec(NamedTuple):
    size: tuple[int, int]
    steps: int
    ctc: bool = False

    @property
    def alphabet(self):
        return ctc.SYMBOLS if self.ctc else ALPHABET

    @property
    def description(self):
        w, h = self.size
        return ctc.INPUT if self.ctc else f"RGB float32 [1,3,{h},{w}] /127.5 -1"


INPUTS = {
    "spatial_attention": InputSpec((160, 64), 8),
    "cnn_ctc": InputSpec(ctc.SIZE, ctc.STEPS, True),
    "svtr": InputSpec(ctc.SIZE, 42, True),
    "translprnet": InputSpec((224, 224), 8),
}
WEIGHTS = {name: PRETRAINED / f"recog_{name}.pt" for name in INPUTS}
SPATIAL_ATTENTION_WEIGHTS = WEIGHTS["spatial_attention"]
CNN_CTC_WEIGHTS = WEIGHTS["cnn_ctc"]
DUAL_SCALE_CHECKPOINT = "recog_dual_scale_transformer.pt"

ONNX_FILES = {name: f"recog_{name}.onnx" for name in (*WEIGHTS, "fusion")}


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
