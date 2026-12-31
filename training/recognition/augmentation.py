"""Training-only image transforms. Input caches are always read-only."""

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


def jitter_crops(rgb, rng, *, probability, shift_pixels, corner_pixels):
    """Perturb only training crops, in rectified input pixels. Never mutate the shared cache."""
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


def noise_sharpen(image, rng):
    if rng.random() < 0.5:
        noise = rng.normal(0, rng.uniform(2, 9), image.shape)
        return np.clip(image + noise, 0, 255).astype(np.uint8)
    k = rng.uniform(0.3, 0.9)
    return cv2.addWeighted(image, 1 + k, cv2.GaussianBlur(image, (3, 3), 0.8), -k, 0)


def photometric(image, rng):
    kind = rng.integers(3)
    if kind == 0:
        return 255 - image
    if kind == 1:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)[..., None]
    gains = rng.uniform(0.75, 1.25, (1, 1, 3))
    return np.clip(image * gains + rng.uniform(-12, 12), 0, 255).astype(np.uint8)


EFFECTS = {
    "blur": (blur, 581),
    "lighting": (lighting, 582),
    "noise_sharpen": (noise_sharpen, 594),
    "photometric": (photometric, 593),
}


def enabled(recipe):
    return bool(recipe and recipe.keys() & (EFFECTS.keys() | {"deformation", "jitter"}))


class Augmenter:
    """Independent RNG streams per epoch. Full-network checkpoints preserve their positions."""

    def __init__(self, recipe, seed, epoch, state=None):
        self.deformation = recipe.get("deformation")
        self.jitter = recipe.get("jitter")
        self.offset = seed + epoch
        self.shape_rng = np.random.default_rng([seed, epoch, 391])
        self.crop_rng = np.random.default_rng([seed, epoch])
        self.effects = [
            (op, recipe[key]["probability"], np.random.default_rng([seed, epoch, stream]))
            for key, (op, stream) in EFFECTS.items()
            if key in recipe
        ]
        self.streams = [self.shape_rng, self.crop_rng, *(item[2] for item in self.effects)]
        if state is not None:
            for rng, saved in zip(self.streams, state, strict=True):
                rng.bit_generator.state = saved

    def state(self):
        return tuple(rng.bit_generator.state for rng in self.streams)

    def __call__(self, frames, ids, colors=None):
        # Callers supply a fresh batch, never a writable slice of the pixel cache.
        if self.jitter:
            frames = jitter_crops(frames, self.crop_rng, **self.jitter)
        if self.deformation:
            for i, idx in enumerate(ids):
                kind = (int(idx) + self.offset) % 3
                frames[i] = view(frames[i], kind, self.shape_rng, **self.deformation)
        for transform, probability, rng in self.effects:
            for i in np.flatnonzero(rng.random(len(frames)) < probability):
                frames[i] = transform(frames[i], rng)
                # Only the number remains a reliable target after a colour change.
                if transform is photometric:
                    if colors is None:
                        raise ValueError("Photometric augmentation requires batch colour labels")
                    colors[i] = -1
        return frames
