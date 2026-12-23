"""Promote verified training exports to the shared model library, independent of the default selection."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import MODELS, file_sha256
from .acceptance import approval, targets
from .bundle import POSE, verify
from .data.paths import task_keys
from .inference import Detector, RecognitionModel


def publish(run, *, target=None, library=MODELS, confirm=None):
    manifest = file_sha256(run / "run.json")
    meta = json.loads((run / "run.json").read_bytes())
    if meta["args"]["run"] != run.name or not meta.get("checkpoints") or not meta.get("artifacts"):
        raise ValueError(f"Expected a completed export in {run}")
    checkpoints = task_keys(meta["checkpoints"])
    roles = targets(meta, target)
    report = approval(run, roles, confirm)
    if report["evidence"]["run.json"] != manifest:
        raise ValueError("Training manifest changed during approval")
    export = run / "models"
    # Check the models and all requested files before changing the library.
    plan = {}
    if "detector" in roles:
        detector = Detector(export)
        for side in (384, 640):
            detector.detect(np.full((180, 320, 3), 114, np.uint8), long_side=side)
        plan["detector"] = (library / "detector", [POSE])
    if "recognition" in roles:
        recognition = RecognitionModel(export, recognizer=meta["args"]["recognizer"])
        recognition.read(np.zeros((*recognition.size[::-1], 3), np.uint8))
        dest = library / "recognition" / recognition.recognizer
        plan["recognition"] = (dest, [recognition.path.name, "interface.json"])

    with TemporaryDirectory(dir=library) as work:
        for role, (dest, files) in plan.items():
            if dest.exists() and (
                dest.is_symlink() or set(p.name for p in dest.iterdir()) - {*files, "source.json"}
            ):
                raise ValueError(f"Unexpected files in {dest}")
            staging = Path(work) / role
            staging.mkdir()
            for filename in files:
                shutil.copyfile(export / filename, staging / filename)
            artifacts = {file: meta["artifacts"].get(file) for file in files}
            verify(staging, artifacts)
            source = dict(
                run=run.name,
                action=meta["args"]["action"],
                checkpoint_sha256=checkpoints[role],
                acceptance_sha256=confirm,
                reviewer=report["review"]["reviewer"],
                artifacts=artifacts,
            )
            (staging / "source.json").write_text(json.dumps(source, indent=2) + "\n")
        replaced = []
        try:
            for role, (dest, _) in plan.items():
                dest.parent.mkdir(exist_ok=True)
                previous = Path(work) / f"previous-{role}"
                if dest.exists():
                    dest.rename(previous)
                replaced.append((role, dest, previous))
                (Path(work) / role).rename(dest)
        except OSError:
            for role, dest, previous in reversed(replaced):
                if dest.exists():
                    dest.rename(Path(work) / role)
                if previous.exists():
                    previous.rename(dest)
            raise
    for dest, _ in plan.values():
        print(f"Published {run.name} -> {dest}")
