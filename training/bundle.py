"""Verify and stage ONNX models for mobile or desktop. Also runs with stock Python 3.9 in mobile builds."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from . import COLORS, MODELS, file_sha256
from .recognition import INPUTS, ONNX_FILES, ONNX_RECOGNIZERS

POSE = "pose26.onnx"
REFERENCE_DIRS = {
    "cnn_ctc_ref": Path("reference/we0091234"),
    "clearlpr": Path("reference/SunlifeV"),
}
REFERENCE = ONNX_FILES["cnn_ctc_ref"]
CTC_REFERENCE_PATH = REFERENCE_DIRS["cnn_ctc_ref"] / REFERENCE
CATALOG = "recognizers.json"
TITLES = {
    "spatial_attention": "SpatialAttention",
    "cnn_ctc": "CNN + CTC",
    "svtr": "SVTR-T",
    "translprnet": "TransLPRNet",
    "cnn_ctc_ref": "原版 CNN + CTC",
    "clearlpr": "原版 ClearLPR",
}


def verify(folder, artifacts):
    for filename, digest in artifacts.items():
        if file_sha256(folder / filename) != digest:
            raise ValueError(f"{folder / filename} differs from its export")


def published(folder, files):
    source = json.loads((folder / "source.json").read_bytes())
    if set(source["artifacts"]) != set(files):
        raise ValueError(f"Incomplete release in {folder}")
    verify(folder, source["artifacts"])
    return source


def detector_path(models):
    if (models / "selection.json").exists():
        models = models / "detector"
        published(models, [POSE])
    return models / POSE


def recognition_path(models, recognizer=None):
    """The shared library uses named subdirectories. A run contains one flat export."""
    selection = models / "selection.json"
    if selection.exists():
        if recognizer is None:
            recognizer = json.loads(selection.read_bytes())["recognizer"]
        if recognizer not in ONNX_RECOGNIZERS:
            raise ValueError(f"Unknown recognizer: {recognizer}")
        models = models / REFERENCE_DIRS.get(recognizer, Path("recognition") / recognizer)
        if not models.is_dir():
            raise ValueError(f"{recognizer} has not been published in {models.parent}")
        published(models, [ONNX_FILES[recognizer], "interface.json"])
    meta = json.loads((models / "interface.json").read_bytes())
    name = meta.get("recognizer")
    if name not in ONNX_RECOGNIZERS:
        raise ValueError(f"Unknown recognizer: {name}")
    if recognizer is not None and name != recognizer:
        raise ValueError(f"Requested {recognizer}, found {name} in {models}")
    path = models / ONNX_FILES[name]
    check_interface(meta, name, path, ONNX_RECOGNIZERS[name])
    return name, path


# Archived paired-evaluation scripts import this exact symbol.
reader_path = recognition_path


def check_interface(meta, name, path, spec):
    if (
        meta.get("recognizer") != name
        or meta.get("alphabet") != spec.alphabet
        or meta.get("input") != spec.description
        or meta.get("detail") is not None
        or meta.get("blank") != 0
        or meta.get("color_order") != ([] if name == "clearlpr" else COLORS)
        or meta.get("weights_sha256") != file_sha256(path)
    ):
        raise ValueError(f"Recognition model and interface are incompatible: {path}")


def app_files(models, default, recognition, *, macos, candidate=False):
    """All apps include published recognizers and both references. Only Mac includes previews."""
    files = {}
    entries = []
    for name in ONNX_RECOGNIZERS:
        title = TITLES[name]
        spec = None
        if name == default and recognition is not None:
            path = recognition
            if candidate:
                title += " · 候选"
        elif name in REFERENCE_DIRS or (name in INPUTS and (models / "recognition" / name).is_dir()):
            _, path = recognition_path(models, name)
        elif macos and (models / "experimental" / name).is_dir():
            path = models / "experimental" / name / ONNX_FILES[name]
            spec = INPUTS[name]
            source = published(path.parent, [path.name, "interface.json"])
            if "epoch" in source:
                title += f" · 预览第 {source['epoch']} 轮"
        else:
            continue
        files[path.name] = path
        meta = json.loads((path.parent / "interface.json").read_bytes())
        if spec is not None:
            check_interface(meta, name, path, spec)
        entries.append(dict(meta, name=title, file=path.name))
    if default not in {item["recognizer"] for item in entries}:
        raise ValueError(f"Unknown recognizer: {default}")
    files[CATALOG] = json.dumps({"default": default, "recognizers": entries}, ensure_ascii=False).encode()
    return files


def stage(
    destination, *, models=MODELS, recognizer=None, reference=False, mobile=False, macos=False, candidate=None
):
    """Desktop tools take one flat export. Apps share a detector and a catalog of named recognizers."""
    if destination.resolve().is_relative_to(models.resolve()):
        raise ValueError("Choose a separate build directory")
    if mobile and macos:
        raise ValueError("Select a single application platform")
    files = {POSE: detector_path(models)}
    if candidate:
        if destination.resolve().is_relative_to(candidate.resolve()):
            raise ValueError("Choose an output outside the candidate run")
        run = json.loads((candidate / "run.json").read_bytes())
        if run["args"]["run"] != candidate.name or not run.get("checkpoints"):
            raise ValueError("Expected a completed run")
        export = candidate / "models"
        verify(export, run["artifacts"])
        roles = run["checkpoints"]
        report = candidate / "acceptance.json"
        if report.is_file():
            accepted = json.loads(report.read_bytes())
            if accepted.get("evidence", {}).get("run.json") != file_sha256(candidate / "run.json"):
                raise ValueError("Candidate changed after acceptance")
            roles = accepted["targets"]
        if (
            not roles
            or not set(roles) <= {"recognition", "detector"}
            or not set(roles) <= run["checkpoints"].keys()
        ):
            raise ValueError("Invalid candidate targets")
        if "detector" in roles:
            files[POSE] = export / POSE
        if "recognition" in roles:
            name, recognition = recognition_path(export, recognizer)
            if name != run["args"]["recognizer"]:
                raise ValueError("Candidate model mismatch")
        else:
            name, recognition = recognition_path(models, recognizer)
    elif macos:
        name = recognizer or json.loads((models / "selection.json").read_bytes())["recognizer"]
        recognition = None
    else:
        name, recognition = recognition_path(models, recognizer)
    if mobile or macos:
        files.update(app_files(models, name, recognition, macos=macos, candidate=bool(candidate)))
    else:
        files.update({"recog.onnx": recognition, "interface.json": recognition.parent / "interface.json"})
    if reference and REFERENCE not in files:
        files[REFERENCE] = recognition_path(models, "cnn_ctc_ref")[1]
    destination.mkdir(parents=True, exist_ok=True)
    generated = {"recog.onnx", "interface.json", CATALOG, *ONNX_FILES.values()}
    # A retired recognizer is absent from ONNX_FILES, but may remain in an incremental Mac build.
    previous = destination / CATALOG
    if macos and previous.is_file():
        for entry in json.loads(previous.read_bytes())["recognizers"]:
            generated.add(f"recog_{entry['recognizer']}.onnx")
    # Xcode permits writing only declared outputs inside the app.
    with TemporaryDirectory(dir=None if mobile or macos else destination) as tmp:
        for filename, source in files.items():
            target = Path(tmp) / filename
            if isinstance(source, bytes):
                target.write_bytes(source)
            else:
                shutil.copyfile(source, target)
        for filename in files:
            shutil.move(Path(tmp) / filename, destination / filename, copy_function=shutil.copyfile)
    # Incremental builds may still contain a previous export or a retired recognizer.
    for path in destination.iterdir():
        if path.name in generated and path.name not in files:
            path.unlink()
    return name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="generated models directory")
    parser.add_argument("--recognizer", choices=TITLES)
    parser.add_argument("--candidate", type=Path, help="preview an exported run without publishing")
    platform = parser.add_mutually_exclusive_group()
    platform.add_argument(
        "--mobile", action="store_true", help="include published mobile recognizers and originals"
    )
    platform.add_argument("--macos", action="store_true", help="include all recognizers and a menu")
    parser.add_argument(
        "--reference", action="store_true", help="also include the original CNN + CTC in a flat export"
    )
    args = parser.parse_args()
    try:
        selected = stage(
            args.output,
            recognizer=args.recognizer,
            reference=args.reference,
            mobile=args.mobile,
            macos=args.macos,
            candidate=args.candidate,
        )
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    print(f"Higgs LPR: pose26 + {selected} (default) -> {args.output}")
