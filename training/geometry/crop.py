"""Compare predicted/annotated corners and their axis-aligned bounding box."""

import numpy as np

from training.inference import rectify


def rectangle(quad):
    points = np.float32(quad)
    lo, hi = points.min(0), points.max(0)
    return np.float32([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]])


def add_options(parser):
    parser.add_argument("--box", action="store_true", help="use only the enclosing rectangle")


class Cropper:
    def __init__(self, *, box=False):
        self.mode = "box" if box else "corners"

    def corners(self, image, quad):
        return rectangle(quad) if self.mode == "box" else quad

    def __call__(self, image, quad, size):
        return rectify(image, self.corners(image, quad), size)
