"""Freeze the queue code once, without copying datasets, model weights or run output."""

import shutil
from pathlib import Path

from training import OUTPUT, file_sha256
from training import ROOT as TRAINING
from training.artifacts import write_json

from . import ROOT

if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    target = OUTPUT / ".snapshots" / ROOT.name
    target.mkdir(parents=True, exist_ok=False)
    files = {}
    for tree in (TRAINING, TRAINING.parent / "experiments"):
        for folder, dirs, names in tree.walk():
            dirs[:] = [d for d in dirs if d not in ("build", "output", "pretrained", "__pycache__", ".venv")]
            for name in names:
                if not name.endswith((".py", ".toml", ".json")):
                    continue
                src = folder / name
                dest = target / src.relative_to(TRAINING.parent)
                dest.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(src, dest)
                files[str(dest.relative_to(target))] = file_sha256(dest)
    write_json(target / "files.json", files)
    shutil.copyfile(Path(__file__).with_name("start.sh"), ROOT / "start.sh")
    print("Frozen", len(files), "files", target)
