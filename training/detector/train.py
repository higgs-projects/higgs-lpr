"""Generate YOLO Pose labels from training and validation annotations only."""

import shutil
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import yaml
from PIL import Image

from training import file_sha256
from training.data.manifest import load, records

from . import INITIAL_WEIGHTS


def pose_label(plate, width, height):
    q = np.asarray(plate["corners"], dtype=float) / [width, height]
    lo, hi = q.min(axis=0), q.max(axis=0)
    values = np.r_[(lo + hi) / 2, hi - lo, q.ravel()]
    return str(int(plate["double_row"])) + " " + " ".join(f"{v:.8f}" for v in values)


def stage_image(source, target):
    # Keep a private copy. YOLO can repair JPEG files in place during validation.
    raw = source.read_bytes()
    if raw.startswith(b"\xff\xd8") and raw.endswith(b"\xff\xd9"):
        with Image.open(BytesIO(raw)) as image:
            if image.getexif().get(274, 1) == 1:
                target.with_suffix(".jpg").write_bytes(raw)
                return image.size
    # Annotations use the stored pixels, irrespective of EXIF rotation.
    image = load(source)
    if not cv2.imwrite(str(target.with_suffix(".png")), image):
        raise OSError("Failed to stage detector image")
    return image.shape[1], image.shape[0]


def dataset(root, folder, *, holdout=None):
    for split in ("train", "val"):
        images, labels = folder / "images" / split, folder / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for i, (source, row) in enumerate(records(root, split)):
            if row.get("kind", "scene") != "scene":
                continue
            plates = row["plates"]
            if (
                holdout
                and split == "train"
                and (
                    (row.get("sha256") or file_sha256(source)) in holdout[1]
                    or any(p.get("number") in holdout[0] for p in plates)
                )
            ):
                continue
            w, h = stage_image(source, images / str(i))
            lines = [pose_label(p, w, h) for p in plates]
            (labels / f"{i}.txt").write_text("\n".join(lines))
    spec = folder / "pose.yaml"
    spec.write_text(
        yaml.safe_dump(
            dict(
                path=str(folder),
                train="images/train",
                val="images/val",
                names=["single", "double"],
                kpt_shape=[4, 2],
                flip_idx=[1, 0, 3, 2],
            )
        )
    )
    return spec


def train(args, folder):
    from ultralytics import YOLO

    model = YOLO(str(INITIAL_WEIGHTS), task="pose")
    with TemporaryDirectory(prefix="data-", dir=folder) as temp:
        spec = dataset(args.data, Path(temp), holdout=getattr(args, "_test_holdout", None))
        model.train(
            data=str(spec),
            project=str(folder),
            name="fit",
            exist_ok=False,
            freeze=0,
            fraction=1.0,
            imgsz=args.detector_size,
            epochs=args.detector_epochs,
            batch=args.detector_batch,
            device=args.detector_device,
            workers=0,
            seed=args.seed,
            amp=False,
            fliplr=0.0,
            flipud=0.0,
            mosaic=0.0,
            plots=False,
            save=True,
        )
    best = model.trainer.best
    if not best.is_file():
        raise RuntimeError("YOLO produced no best checkpoint")
    shutil.copy2(best, folder / "best.pt")
