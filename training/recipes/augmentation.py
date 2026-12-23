"""Training-only image transforms. Input caches are always read-only."""

import cv2
import numpy as np


def jitter_crops(rgb, rng, *, probability, shift_pixels, corner_pixels):
    """Perturb only training crops, in 160 x 64 rectified pixels. Never mutate the shared cache."""
    if not probability:
        return rgb
    augmented = rgb.copy()
    _, h, w, _ = rgb.shape
    corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    for i in np.flatnonzero(rng.random(len(rgb)) < probability):
        shift = rng.uniform(-shift_pixels, shift_pixels, size=(1, 2))
        offsets = shift + rng.uniform(-corner_pixels, corner_pixels, size=(4, 2))
        matrix = cv2.getPerspectiveTransform(corners + offsets.astype(np.float32), corners)
        cv2.warpPerspective(rgb[i], matrix, (w, h), dst=augmented[i], borderMode=cv2.BORDER_REPLICATE)
    return augmented


def view(image, kind, rng, *, segments, horizontal, vertical):
    """0 original, 1 local horizontal stretch, 2 stretch plus vertical deformation."""
    if not kind:
        return image
    h, w = image.shape[:2]
    cuts = np.linspace(0, w - 1, segments + 1)
    x = cuts.copy()
    x[1:-1] += rng.uniform(-horizontal, horizontal, segments - 1) * w / segments
    mx = np.interp(np.arange(w), cuts, x).astype("f")
    my = np.arange(h, dtype="f")[:, None]
    mx = np.broadcast_to(mx, (h, w)).copy()
    if kind == 2:
        top, bottom = rng.uniform(-vertical, vertical, (2, segments + 1)) * h
        dy = np.interp(np.arange(w), cuts, top)
        end = np.interp(np.arange(w), cuts, bottom)
        my = my + dy + (end - dy) * my / (h - 1)
    else:
        my = np.broadcast_to(my, (h, w))
    return cv2.remap(
        image, mx, np.ascontiguousarray(my, dtype="f"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def augmented_batches(images, order, batch, *, seed, epoch, deformation=None):
    """Rotate each row through three views. A fresh epoch stream also works on resume."""
    rng = np.random.default_rng([seed, epoch, 391])
    for start in range(0, len(order), batch):
        ids = order[start : start + batch]
        frames = images[ids]
        if deformation:
            for i, idx in enumerate(ids):
                kind = (int(idx) + epoch + seed) % 3
                frames[i] = view(frames[i], kind, rng, **deformation)
        yield ids, frames
