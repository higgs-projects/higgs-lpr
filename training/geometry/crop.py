"""Fixed or learned corner geometry shared by demos and source benchmarks. No torch import."""

from pathlib import Path

import numpy as np

from training import file_sha256
from training.inference import rectify, session

SIZE = (94, 24)


def rectangle(quad, offsets=None):
    points = np.float32(quad)
    lo, hi = points.min(0), points.max(0)
    if offsets is not None:
        shift = np.clip(offsets, -(hi - lo) * 0.20, (hi - lo) * 0.20)
        lo, hi = lo + shift[0], hi + shift[1]
    return np.float32([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]])


def normalize(image):
    return np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 127.5 - 1


def add_options(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--box", action="store_true", help="use only the enclosing rectangle")
    group.add_argument("--ptn", type=Path, help="path to a PTN corner regressor ONNX for box correction")


class Cropper:
    """Compare the same rectangle with and without a learned refinement."""

    def __init__(self, *, box=False, ptn=None):
        if box and ptn:
            raise ValueError("Choose either a plain box or PTN")
        self.mode = "ptn" if ptn else "box" if box else "corners"
        self.model = None
        self.digest = None
        if ptn:
            path = Path(ptn).expanduser()
            self.digest = file_sha256(path)
            self.model = session(path, threads=1)

    def corners(self, image, quad):
        if self.mode == "corners":
            return quad
        box = rectangle(quad)
        if self.model is None:
            return box
        small = normalize(rectify(image, box, SIZE))[None]
        (points,) = self.model.run(["corners"], {"image": small})
        if points.shape != (1, 4, 2) or not np.isfinite(points).all():
            raise ValueError("Invalid PTN corner prediction")
        # Lift the prediction back to the original image, avoiding a second crop resize.
        return box[0] + (points[0] + 1) * (box[2] - box[0]) / 2

    def __call__(self, image, quad, size):
        return rectify(image, self.corners(image, quad), size)
