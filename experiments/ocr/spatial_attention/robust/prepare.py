"""Prepare once, publishing the complete pool with a single rename."""

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from training.sampling.holdout import build

from . import ROOT, arguments


def prepare():
    cv2.setNumThreads(1)
    ROOT.mkdir(parents=True, exist_ok=True)
    dest = ROOT / "pool"
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp) / "pool"
        folder.mkdir()
        build(arguments(), folder)
        folder.rename(dest)


if __name__ == "__main__":
    prepare()
