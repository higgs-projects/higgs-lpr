"""Camera degradation pairs and a shared residual restoration front end."""

import cv2
import numpy as np
from torch import nn
from torch.nn import functional as F


def capture(small, large, rng):
    """The target is the original training crop after geometry, before optical degradation."""
    if rng.random() < 0.40:
        return small, large, small
    # Degrade once in sensor space, then sample both views from the same observation.
    w = int(rng.integers(62, 241))
    x = cv2.resize(large, (w, round(w * 0.4)), interpolation=cv2.INTER_AREA)
    fault = rng.integers(4)
    if fault == 0:
        k = int(rng.choice([3, 5, 7, 9]))
        kernel = np.zeros((k, k), np.float32)
        angle = rng.uniform(-np.pi / 2, np.pi / 2)
        r = k // 2
        dx, dy = round(r * np.cos(angle)), round(r * np.sin(angle))
        cv2.line(kernel, (r - dx, r - dy), (r + dx, r + dy), 1)
        x = cv2.filter2D(x, -1, kernel / kernel.sum())
    elif fault == 1:
        x = cv2.GaussianBlur(x, (7, 7), float(rng.uniform(0.6, 1.8)))
    if fault >= 2 or rng.random() < 0.30:
        dark = rng.random() < 0.5
        gamma = rng.uniform(1.3, 2.4) if dark else rng.uniform(0.45, 0.82)
        gain = rng.uniform(0.45, 0.90) if dark else rng.uniform(1.05, 1.35)
        lut = np.clip(gain * 255 * (np.arange(256) / 255) ** gamma, 0, 255).astype(np.uint8)
        x = cv2.LUT(x, lut)
    noise = rng.normal(0.0, rng.uniform(0.5, 5), x.shape[:2]).astype(np.float32)
    x = np.clip(x + noise[:, :, None], 0, 255).astype(np.uint8)
    if rng.random() < 0.50:
        ok, data = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 91))])
        if not ok:
            raise ValueError("Camera simulation failed")
        x = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return cv2.resize(x, (160, 64)), cv2.resize(x, (320, 128)), small


class Restorer(nn.Sequential):
    """Start at identity. Apply the same learned correction at both resolutions."""

    def __init__(self):
        super().__init__(
            nn.Conv2d(3, 24, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(24, 12, 3, padding=1),
            nn.PixelShuffle(2),
        )
        nn.init.zeros_(self[-2].weight)
        nn.init.zeros_(self[-2].bias)

    def restore(self, small, large):
        residual = self(small).tanh()
        high = F.interpolate(residual, scale_factor=2, mode="bilinear", align_corners=False)
        return (small + residual).clamp(-1, 1), (large + high).clamp(-1, 1)

    @staticmethod
    def loss(restored, target):
        error = restored - target
        dx = error[:, :, :, 1:] - error[:, :, :, :-1]
        dy = error[:, :, 1:] - error[:, :, :-1]
        return error.abs().mean() + 0.5 * (dx.abs().mean() + dy.abs().mean())
