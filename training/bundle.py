"""Select and verify a single pair of ONNX models. Also runs with stock Python 3.9 in mobile builds."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from . import COLORS, MODELS, file_sha256
from .recognition import INPUTS, ONNX_FILES

POSE = "pose26.onnx"
REFERENCE = "recog_cnn_ctc_ref.onnx"


def verify(folder, artifacts):
    for filename, digest in artifacts.items():
        if file_sha256(folder / filename) != digest:
            raise ValueError(f"{folder / filename} differs from its export")


def published(folder, files):
    source = json.loads((folder / "source.json").read_bytes())
    if set(source["artifacts"]) != set(files):
        raise ValueError(f"Incomplete release in {folder}")
    verify(folder, source["artifacts"])


def detector_path(models):
    if (models / "selection.json").exists():
        models = models / "detector"
        published(models, [POSE])
    return models / POSE


def reader_path(models, recognizer=None):
    """The shared library uses named subdirectories. A run contains one flat export."""
    selection = models / "selection.json"
    if selection.exists():
        if recognizer is None:
            recognizer = json.loads(selection.read_bytes())["recognizer"]
        if recognizer not in INPUTS:
            raise ValueError(f"Unknown recognizer: {recognizer}")
        models = models / "recognition" / recognizer
        if not models.is_dir():
            raise ValueError(f"{recognizer} has not been published in {models.parent}")
        published(models, [ONNX_FILES[recognizer], "interface.json"])
    meta = json.loads((models / "interface.json").read_bytes())
    name = meta.get("recognizer")
    if name not in INPUTS:
        raise ValueError(f"Unknown recognizer: {name}")
    if recognizer is not None and name != recognizer:
        raise ValueError(f"Requested {recognizer}, found {name} in {models}")
    path = models / ONNX_FILES[name]
    spec = INPUTS[name]
    if (
        meta.get("alphabet") != spec.alphabet
        or meta.get("input") != spec.description
        or meta.get("blank") != 0
        or meta.get("color_order") != COLORS
        or meta.get("weights_sha256") != file_sha256(path)
    ):
        raise ValueError("Reader and interface are incompatible")
    return name, path


def stage(destination, *, models=MODELS, recognizer=None, reference=False):
    """Use stable bundle names so switching the recognizer never leaves another reader in the app."""
    name, reader = reader_path(models, recognizer)
    files = {
        POSE: detector_path(models),
        "recog.onnx": reader,
        "interface.json": reader.parent / "interface.json",
    }
    if reference:
        files[REFERENCE] = models / "reference" / REFERENCE
    if destination.resolve().is_relative_to(models.resolve()):
        raise ValueError("Choose a separate build directory")
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as tmp:
        for filename, source in files.items():
            shutil.copyfile(source, Path(tmp) / filename)
        for filename in files:
            (Path(tmp) / filename).replace(destination / filename)
    if not reference:
        (destination / REFERENCE).unlink(missing_ok=True)
    return name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="generated models directory")
    parser.add_argument("--recognizer", choices=INPUTS)
    parser.add_argument("--reference", action="store_true", help="include Android comparison model")
    args = parser.parse_args()
    try:
        selected = stage(args.output, recognizer=args.recognizer, reference=args.reference)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    print(f"Higgs LPR: pose26 + {selected} -> {args.output}")
