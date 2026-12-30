"""Read the actual exported OCR graph. All processing is CPU-only and out of process."""

import base64

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch.nn import functional as F

from training import file_sha256
from training.inference import RecognitionModel
from training.recognition import INPUTS
from training.recognition.export import RECOGNITION_MODELS
from training.recognition.layers import ctc


def encode(data):
    return base64.b64encode(data).decode("ascii")


def heatmap(array):
    data = np.maximum(0, array)
    scale = float(data.max())
    if not scale:
        return None
    return [*data.shape, encode((data / scale * 255).round().astype("uint8"))]


def emitted(ids, is_ctc):
    return np.flatnonzero(ctc.emissions(ids) if is_ctc else ids != 0)


def taps(graph, model):
    nodes = graph.graph.node
    if model == "spatial_attention":
        scores = {n.output[0] for n in nodes if n.op_type == "Softmax"}
        (pool,) = [n for n in nodes if n.op_type == "MatMul" and n.input[0] in scores]
        (norm,) = [n for n in nodes if n.op_type == "ReduceL2" and "classifier" in n.name]
        return [(pool.input[0], [1, 8, 320]), (norm.input[0], [1, 8, 128])]
    if model == "svtr":
        attn = [n for n in nodes if n.op_type == "Softmax"][-1]
        linear = [n for n in nodes if n.op_type == "MatMul" and "/text/" in n.name][-1]
        return [(attn.output[0], [1, 8, 126, 126]), (linear.input[0], [1, 42, 192])]
    (conv,) = [n for n in nodes if n.op_type == "Conv" and n.input[1] == "text.weight"]
    (pool,) = [n for n in nodes if n.output[0] == conv.input[0]]
    return [(pool.input[0], [1, 128, 5, 20]), (pool.output[0], [1, 128, 1, 21])]


class Explainer:
    def __init__(self, model, path, digest, checkpoint=None):
        self.model = model
        self.spec = INPUTS[model]
        self.reader = RecognitionModel(path.parent, recognizer=model, threads=1)
        if self.reader.path != path or file_sha256(path) != digest:
            raise ValueError("Unverified model")
        graph = onnx.load(path, load_external_data=False)
        outputs = taps(graph, model)
        for name, shape in outputs:
            graph.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.net = ort.InferenceSession(graph.SerializeToString(), opts, providers=["CPUExecutionProvider"])
        self.outputs = ["characters", *(v for v, _ in outputs)]
        self.module = None
        if model == "cnn_ctc":
            tensors = {t.name: t for t in graph.graph.initializer}
            self.weights = [
                torch.tensor(onnx.numpy_helper.to_array(tensors[k])) for k in ("text.weight", "text.bias")
            ]
        elif checkpoint:
            self.module = RECOGNITION_MODELS[model].restore(checkpoint).eval().requires_grad_(False)

    def gradient(self, x, activation, ids, steps):
        if self.model == "cnn_ctc":
            visual = torch.tensor(activation, requires_grad=True)
            out = F.conv2d(F.max_pool2d(visual, (5, 2), 1, (0, 1)), *self.weights).squeeze(2).transpose(1, 2)
        elif self.module is not None:
            net = self.module
            image = torch.tensor(x)
            if self.model == "spatial_attention":
                visual = net.trunk(image).detach().requires_grad_(True)
                out = net.spatial(net.spatial.extract(visual))
            else:
                visual = net.stages(net.stem(image) + net.position).detach().requires_grad_(True)
                out = net.text(visual.mean(2).transpose(1, 2))
        else:
            return {}
        # Compute the gradient of the chosen logit, not a surrogate attention map.
        maps = {}
        for t in steps:
            if int(out[0, t].argmax()) != ids[t]:
                continue
            (grad,) = torch.autograd.grad(out[0, t, ids[t]], visual, retain_graph=True)
            cam = (visual.detach() * grad.mean((2, 3), keepdim=True)).sum(1)[0].numpy()
            maps[t] = heatmap(cam)
        return maps

    def inspect(self, crop):
        spec = self.spec
        image = cv2.resize(crop, spec.size)
        x = ctc.normalize(image) if spec.ctc else image[:, :, ::-1].transpose(2, 0, 1).astype("f") / 127.5 - 1
        logits, attn, vectors = self.net.run(self.outputs, {"image": x[None]})
        ids = logits[0].argmax(1)
        emitted_ids = emitted(ids, spec.ctc)
        text = "".join(spec.alphabet[k] for k in ids[emitted_ids])
        if text != self.reader.read(image)[0]:
            raise ValueError("Diagnostic graph changed greedy decoding")
        probs = torch.tensor(logits[0]).softmax(1).numpy()
        cams = self.gradient(x[None], attn, ids, emitted_ids)
        if self.model == "cnn_ctc":
            vectors = vectors.squeeze(2).transpose(0, 2, 1)
        tokens = []
        for t in emitted_ids:
            heat = None
            if self.model == "spatial_attention":
                heat = heatmap(attn[0, t].reshape(8, 40))
            if self.model == "svtr":
                # Aggregate three query rows in the selected column, across all eight heads.
                heat = heatmap(attn[0][:, t::42, :].mean((0, 1)).reshape(3, 42))
            tokens.append(dict(t=int(t), cam=cams.get(t), attention=heat))
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 94])
        if not ok:
            raise ValueError("Cannot encode diagnostic crop")
        return dict(
            predicted=text,
            crop=encode(buf),
            tokens=tokens,
            features=vectors[0, emitted_ids],
            steps=[
                [spec.alphabet[k], round(float(probs[t, k]), 4), round(float(probs[t, 0]), 4)]
                for t, k in enumerate(ids)
            ],
        )
