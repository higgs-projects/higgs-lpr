"""Pure ONNX inference for offline evaluation and the Python demo. No PyTorch."""

import json

import cv2
import numpy as np
import onnxruntime as ort

from . import COLORS
from .bundle import detector_path, recognition_path
from .recognition import ONNX_RECOGNIZERS
from .recognition.layers import ctc


def session(path, threads=2):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


class Detector:
    def __init__(self, models, *, threads=2):
        self.path = detector_path(models)
        self.net = session(self.path, threads)

    def retry(self, image):
        """Try alternate scales only after the standard 640px pass returned no boxes."""
        return self.detect(image, long_side=384) or self.detect(image, long_side=960)

    def detect(self, image, *, long_side=640):
        h, w = image.shape[:2]
        scale = long_side / max(h, w)
        dw, dh = [max(1, int(v * scale + 0.5)) for v in (w, h)]
        iw, ih = [max(96, (v + 31) // 32 * 32) for v in (dw, dh)]
        left, top = (iw - dw) // 2, (ih - dh) // 2
        padded = np.full((ih, iw, 3), 114, np.uint8)
        padded[top : top + dh, left : left + dw] = cv2.resize(image, (dw, dh))
        x = padded[:, :, ::-1].transpose(2, 0, 1)[None].astype("f") / 255
        (out,) = self.net.run(["plates"], {"image": x})
        if out.shape != (1, 300, 14):
            raise ValueError("Incompatible detection model")
        found = []
        for row in out[0]:
            if not np.isfinite(row).all() or row[4] < 0.35:
                continue
            if (row[2] - row[0]) / scale < 16 or (row[3] - row[1]) / scale < 6:
                continue
            q = (row[6:].reshape(4, 2) - np.float32([left, top])) / scale
            if not cv2.isContourConvex(q):
                continue
            found.append((q, float(row[4]), bool(row[5] > 0.5)))
            if len(found) == 12:
                break
        return found


class RecognitionModel:
    def __init__(self, models, *, recognizer=None, threads=2):
        self.recognizer, self.path = recognition_path(models, recognizer)
        spec = ONNX_RECOGNIZERS[self.recognizer]
        self.ctc = spec.ctc
        self.size = spec.size
        self.steps = spec.steps
        self.alphabet = spec.alphabet
        self.net = session(self.path, threads)
        # Preserve the upstream ClearLPR graph and its original tensor names.
        dual_output = self.recognizer != "clearlpr_ref"
        meta = json.loads((self.path.parent / "interface.json").read_bytes())
        self.has_color = dual_output and meta.get("color_ready", True)
        self.input_name = "image" if dual_output else "images"
        outputs = ["characters", "colors"] if dual_output else ["logits"]
        w, h = self.size
        if [(i.name, i.type, i.shape) for i in self.net.get_inputs()] != [
            (self.input_name, "tensor(float)", [1, 3, h, w])
        ]:
            raise ValueError("Incompatible recognition input")
        if [output.name for output in self.net.get_outputs()] != outputs:
            raise ValueError("Incompatible recognition outputs")

    def read(self, crop, *, double_row=False):
        if double_row and self.recognizer == "cnn_ctc_ref":
            # Only the upstream 78-class recognizer expects both rows laid out horizontally.
            h, w = crop.shape[:2]
            bottom = crop[h // 3 :]
            top = cv2.resize(crop[: max(1, 5 * h // 12)], (w, len(bottom)))
            crop = np.concatenate((top, bottom), axis=1)
        if self.ctc:
            x = ctc.normalize(crop)[None]
        else:
            rgb = cv2.resize(crop, self.size)[:, :, ::-1].transpose(2, 0, 1)
            x = rgb[None].astype("f") / 127.5 - 1
        outputs = self.net.run(None, {self.input_name: x})
        logits = outputs[0]
        if logits.shape != (1, self.steps, len(self.alphabet)):
            raise ValueError("Incompatible recognition outputs")
        color = None
        if self.has_color:
            if outputs[1].shape != (1, len(COLORS)):
                raise ValueError("Incompatible color output")
            color = COLORS[outputs[1].argmax()]
        ids = logits[0].argmax(1)
        keep = ctc.emissions(ids) if self.ctc else ids != 0
        number = "".join(self.alphabet[k] for k in ids[keep])
        scores = 1 / np.exp(logits[0] - logits[0].max(1, keepdims=True)).sum(1)
        mean = float(scores[keep].mean()) if number else 0.0
        return number, color, mean


def rectify(image, quad, size=(160, 64)):
    w, h = size
    target = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    matrix = cv2.getPerspectiveTransform(np.float32(quad), target)
    return cv2.warpPerspective(image, matrix, size, borderMode=cv2.BORDER_REPLICATE)
