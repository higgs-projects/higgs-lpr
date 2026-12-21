"""Read both resolutions from the same labelled scene. RGB tensors enter the teacher."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from training import COLORS
from training.data.manifest import check_plate, records
from training.inference import rectify

from ..labels import targets
from .restoration import capture


def views(image, quad):
    if quad is None:
        return cv2.resize(image, (160, 64)), cv2.resize(image, (320, 128))
    q = np.float32(quad)
    target = np.float32([[0, 0], [319, 0], [319, 127], [0, 127]])
    transform = cv2.getPerspectiveTransform(q, target)
    high = cv2.warpPerspective(image, transform, (320, 128), borderMode=cv2.BORDER_REPLICATE)
    return rectify(image, q), high


def tensor(images, device):
    return torch.from_numpy(images).to(device).permute(0, 3, 1, 2).contiguous().float() / 127.5 - 1


def degrade(image, rng):
    """Simulate one optical fault, avoiding combinations that erase all plate detail."""
    fault = rng.integers(4)
    if fault == 0:
        # Short motion trails in either direction.
        size = int(rng.choice([5, 7, 9, 11]))
        kernel = np.zeros((size, size), np.float32)
        offset = int(rng.integers(size))
        cv2.line(kernel, (0, offset), (size - 1, size - 1 - offset), 1.0, 1)
        return cv2.filter2D(image, -1, kernel / size)
    if fault == 1:
        return cv2.GaussianBlur(image, (7, 7), float(rng.uniform(0.8, 1.9)))
    if fault == 2:
        scale = rng.uniform(0.19, 0.63)
        offset = rng.choice((0.0, 255.0)) * (1.0 - scale)
        return cv2.convertScaleAbs(image, alpha=scale, beta=offset)
    gamma = rng.choice((0.45, 1.9))
    return cv2.LUT(image, np.uint8(255 * (np.arange(256) / 255) ** gamma))


def augment(small, large, rng, *, difficult=False, camera=False):
    # Apply the same geometry in the two coordinate systems.
    if rng.random() < 0.60:
        sx, sy = rng.uniform(0.94, 1.06, 2)
        dx, dy = rng.uniform(-1.6, 1.6, 2)
        matrix = np.float32(
            [
                [sx, rng.uniform(-0.03, 0.03), (1 - sx) * 80 + dx],
                [rng.uniform(-0.013, 0.013), sy, (1 - sy) * 32 + dy],
            ]
        )
        small = cv2.warpAffine(small, matrix, (160, 64), borderMode=cv2.BORDER_REPLICATE)
        matrix[:, 2] *= 2
        large = cv2.warpAffine(large, matrix, (320, 128), borderMode=cv2.BORDER_REPLICATE)
    if camera:
        return capture(small, large, rng)
    if rng.random() < (0.50 if difficult else 0.22):
        seed = rng.integers(2**31)
        small, large = [degrade(image, np.random.default_rng(seed)) for image in (small, large)]
    if difficult and rng.random() < 0.25:
        # A distant plate may occupy only a few dozen sensor pixels.
        width = int(rng.integers(56, 121))
        low = cv2.resize(large, (width, round(width * 0.4)), interpolation=cv2.INTER_AREA)
        small, large = views(low, None)
    return small, large


class Plates:
    """One labelled quadrilateral per example, including all plates in a scene."""

    def __init__(self, folder, split):
        meta = json.loads((folder / "metadata/dataset.json").read_bytes())
        if meta["task"] != "detector":
            raise ValueError("Teacher requires a labelled scene dataset")
        self.examples, numbers, colors, self.images = [], [], [], set()
        self.double_rows = []
        with (folder / split / "labels.jsonl").open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256")
        for path, row in records(folder, split):
            sha = row["sha256"]
            if row["kind"] != "scene" or sha in self.images:
                raise ValueError("Expected distinct annotated scenes")
            self.images.add(sha)
            digest.update(bytes.fromhex(sha))
            for plate in row["plates"]:
                check_plate(plate, row["width"], row["height"])
                numbers.append(plate["number"])
                self.double_rows.append(plate.get("double_row") is True)
                colors.append(COLORS.index(plate["color"]) if plate.get("color") else -1)
                self.examples.append((path, sha, plate["corners"]))
        self.signature = dict(images=len(self.images), plates=len(numbers), sha256=digest.hexdigest())
        if not numbers or self.signature != meta["splits"][split]:
            raise ValueError(f"Changed or empty teacher split: {split}")
        self.labels = targets(numbers).numpy()
        self.colors = np.asarray(colors, dtype=np.int64)
        self.numbers = set(numbers)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        path, expected, quad = self.examples[index]
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Scene changed since publication")
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise ValueError("Unreadable scene")
        return views(image, quad)

    def batches(self, batch, device, rng=None, *, order=None, difficult=False, camera=False):
        if order is None:
            order = np.arange(len(self)) if rng is None else rng.permutation(len(self))

        # Prefetch a single batch on the host. One producer owns the RNG and MPS stays
        # on the training thread, so worker scheduling never changes the augmentations.
        def pixels(ids):
            pairs = pool.map(self.__getitem__, ids)
            if rng is not None:
                pairs = (augment(a, b, rng, difficult=difficult, camera=camera) for a, b in pairs)
            return tuple(np.stack(images)[..., ::-1].copy() for images in zip(*pairs, strict=True))

        with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(1) as producer:
            pending = producer.submit(pixels, order[:batch])
            for start in range(0, len(order), batch):
                ids = order[start : start + batch]
                images = pending.result()
                if start + batch < len(order):
                    pending = producer.submit(pixels, order[start + batch : start + 2 * batch])
                yield ids, *(tensor(x, device) for x in images)


def training_sets(folder):
    train, val = (Plates(folder, split) for split in ("train", "val"))
    if train.images & val.images or train.numbers & val.numbers:
        raise ValueError("Training and validation overlap")
    return train, val
