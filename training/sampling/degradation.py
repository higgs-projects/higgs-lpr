"""Bounded optical and exposure perturbations for already rectified plates."""

import cv2
import numpy as np


def blur(image, rng):
    height, width = image.shape[:2]
    kind = rng.integers(4)
    if kind == 0:
        size = int(rng.choice([3, 5, 7, 9]))
        kernel = np.zeros((size, size), np.float32)
        dy = int(rng.integers(-size // 3 + 1, size // 3 + 1))
        cv2.line(kernel, (0, size // 2 - dy), (size - 1, size // 2 + dy), 1.0)
        return cv2.filter2D(image, -1, kernel / kernel.sum())
    if kind == 1:
        return cv2.GaussianBlur(image, (0, 0), rng.uniform(0.6, 1.65))
    if kind == 2:
        scale = rng.uniform(0.35, 0.72)
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (width, height))
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(28, 71))])
    if not ok:
        raise ValueError("Failed to simulate compression")
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def lighting(image, rng):
    h, w = image.shape[:2]
    kind = rng.integers(3)
    if kind == 0:
        lut = 255 * (np.arange(256) / 255) ** rng.uniform(1.35, 2.1) * rng.uniform(0.62, 0.95)
        values = cv2.LUT(image, lut.astype(np.float32)) + rng.normal(0, rng.uniform(2, 7), (h, w, 1))
    elif kind == 1:
        values = image.astype(np.float32) * rng.uniform(1.12, 1.48) + rng.uniform(6, 28)
    else:
        y, x = np.ogrid[:h, :w]
        distance = ((x - rng.uniform(0, w)) / (0.27 * w)) ** 2 + ((y - rng.uniform(0, h)) / (0.65 * h)) ** 2
        halo = (rng.uniform(0.3, 0.72) * np.exp(-distance))[..., None]
        values = image * (1 - halo) + 255 * halo
    return np.clip(values, 0, 255).astype(np.uint8)
