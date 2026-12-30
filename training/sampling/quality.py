"""Scene features for within-province sampling."""

import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from math import dist

import cv2
import numpy as np

from training.recognition import INPUTS

# Keep one resolution for quality measurements regardless of the recognizer input size.
SIZE = INPUTS["clearlpr"].size


def pixels(sample):
    return characteristics(sample.read(SIZE), sample.corners)


def characteristics(bgr, corners):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_32F).var()
    # A relative loss of vertical edges is a proxy for horizontal smear.
    dx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0)).mean()
    dy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1)).mean()
    width = np.nan
    if corners is not None:
        a, b, c, d = corners
        width = (dist(a, b) + dist(d, c)) / 2
    values = (gray.mean(), sharpness, dx / (dy + 1), width)
    return values


def quality_groups(features, sources):
    """Calibrate the bottom quintile separately per source, using training rows only."""
    groups, limits = {}, {}
    for col, name in enumerate(("dark", "low_detail", "weak_vertical_edges", "small")):
        values = features[:, col]
        groups[name] = np.zeros(len(values), dtype=bool)
        limits[name] = {}
        for source in np.unique(sources):
            valid = (sources == source) & np.isfinite(values)
            reference = values[valid]
            if len(reference):
                limit = float(np.quantile(reference, 0.2))
                groups[name] |= valid & (values <= limit)
                limits[name][str(source)] = limit
    return groups, limits


def encode_groups(groups):
    return sum(groups[key].astype(np.int32) << i for i, key in enumerate(sorted(groups)))


def measure(stream, numbers, sources):
    """Only isolated real training rows enter this bounded stream."""
    features = np.full((len(numbers), 4), np.nan, dtype=np.float32)

    def eligible():
        for index, sample in zip(range(len(numbers)), stream, strict=True):
            if sample.number != numbers[index]:
                raise ValueError(f"Scene quality row mismatch: {index}")
            yield index, sample

    seen = 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        for batch in batched(eligible(), 128):
            indices, items = zip(*batch, strict=True)
            for index, values in zip(indices, pool.map(pixels, items), strict=True):
                features[index] = values
            seen += len(batch)
            if seen % 8192 == 0:
                # Leave stdout free for the JSON emitted by training sample.
                print("Quality", seen, file=sys.stderr, flush=True)
    return quality_groups(features, sources)
