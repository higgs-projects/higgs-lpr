"""Snapshot research recognizers into the Mac catalog without publishing to mobile."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import MODELS, file_sha256
from .recognition import ONNX_FILES, WEIGHTS
from .recognition.export import RECOGNITION_MODELS, export


def export_preview(key, folder, dest):
    report = folder / "validation.json"
    checkpoint = folder / WEIGHTS[key].name
    record = report.read_bytes()
    info = json.loads(record)
    if (
        info["network"] != RECOGNITION_MODELS[key].__name__
        or checkpoint.stat().st_mtime_ns > report.stat().st_mtime_ns
    ):
        raise ValueError("Expected a completed validation and its matching checkpoint")
    epoch = next(row for row in info["epochs"] if row["epoch"] == info["selected"])
    digest = file_sha256(checkpoint)
    export(checkpoint, dest, recognizer=key)
    if report.read_bytes() != record or file_sha256(checkpoint) != digest:
        raise ValueError("Training advanced during export. Retry with the new validation.")
    return dict(checkpoint_sha256=digest, epoch=epoch["epoch"], exact=epoch["exact"], plates=epoch["plates"])


def snapshot(key, run, library=MODELS):
    folder = run / "recognition"
    dest = library / "experimental" / key
    files = (ONNX_FILES[key], "interface.json")
    with TemporaryDirectory(dir=library) as work:
        staging = Path(work) / key
        staging.mkdir()
        provenance = export_preview(key, folder, staging)
        artifacts = {name: file_sha256(staging / name) for name in files}
        interface = json.loads((staging / "interface.json").read_bytes())
        if interface["recognizer"] != key or interface["weights_sha256"] != artifacts[files[0]]:
            raise ValueError("Export and interface do not match")
        source = dict(run=run.name, action="snapshot", **provenance, artifacts=artifacts)
        (staging / "source.json").write_text(json.dumps(source, indent=2) + "\n")
        dest.parent.mkdir(exist_ok=True)
        previous = Path(work) / "previous"
        if dest.exists():
            if dest.is_symlink() or set(p.name for p in dest.iterdir()) != {*files, "source.json"}:
                raise ValueError(f"Unexpected files in {dest}")
            dest.rename(previous)
        try:
            staging.rename(dest)
        except OSError:
            if previous.exists():
                previous.rename(dest)
            raise
    print(f"{run.name} -> {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recognizer", choices=["svtr", "translprnet"])
    parser.add_argument("run", type=Path, help="Training run directory containing recognition/")
    args = parser.parse_args()
    snapshot(args.recognizer, args.run)
