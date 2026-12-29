#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
exec >>training/output/context-06/queue.log 2>&1
python="$PWD/.venv/bin/python"
cd training/output/.snapshots/context-06
exec /usr/bin/caffeinate -i "$python" -Bu -c '
import json, runpy
from pathlib import Path
import training
from training.artifacts import verify
for name, digest in json.loads(Path("files.json").read_bytes()).items():
    verify(name, digest)
training.OUTPUT = Path.cwd().parents[1]
training.PRETRAINED = training.OUTPUT.parent / "pretrained"
training.MODELS = training.OUTPUT.parents[1] / "models"
runpy.run_module("experiments.ocr.spatial_attention.context", run_name="__main__")
'
