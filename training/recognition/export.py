"""Validate recognition ONNX exports on deterministic inputs."""

import json

import numpy as np
import onnx
import onnxruntime as ort
import torch

from training import COLORS, file_sha256

from . import INPUTS, ONNX_FILES
from .cnn_ctc.net import CNNCTC
from .images import inputs
from .layers import ctc
from .spatial_attention.net import SpatialAttention
from .svtr.net import SVTR
from .translprnet.net import TransLPRNet

RECOGNITION_MODELS = {
    "spatial_attention": SpatialAttention,
    "cnn_ctc": CNNCTC,
    "svtr": SVTR,
    "translprnet": TransLPRNet,
}


def convert(model, sample, path):
    torch.onnx.export(
        model,
        (sample[:1],),
        str(path),
        opset_version=17,
        input_names=["image"],
        output_names=["characters", "colors"],
        dynamo=False,
    )
    onnx.checker.check_model(str(path))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    outputs = [sess.run(None, {"image": sample[i : i + 1].numpy()}) for i in range(len(sample))]
    expected = model(sample)
    for j, tensor in enumerate(expected):
        a = np.concatenate([r[j] for r in outputs])
        b = tensor.numpy()
        print("output", a.shape, "max abs diff", np.abs(a - b).max())
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Non-finite recognition outputs")
        if not np.array_equal(a.argmax(-1), b.argmax(-1)):
            raise ValueError("ONNX predictions differ from PyTorch")


@torch.no_grad()
def export(checkpoint, models, *, recognizer):
    if recognizer not in RECOGNITION_MODELS:
        raise ValueError(f"Unknown recognizer: {recognizer}")
    if recognizer == "spatial_attention":
        model = SpatialAttention.restore(checkpoint, require_color=True)
    else:
        model = RECOGNITION_MODELS[recognizer].restore(checkpoint)

    rng = np.random.default_rng(3912)
    spec = INPUTS[recognizer]
    w, h = spec.size
    images = rng.integers(0, 256, (4, h, w, 3), dtype=np.uint8)
    sample = torch.from_numpy(np.stack([ctc.normalize(im) for im in images])) if spec.ctc else inputs(images)
    path = models / ONNX_FILES[recognizer]
    convert(model, sample, path)
    meta = dict(
        recognizer=recognizer,
        input=spec.description,
        alphabet=spec.alphabet,
        blank=0,
        color_order=COLORS,
        weights_sha256=file_sha256(path),
    )
    (models / "interface.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
