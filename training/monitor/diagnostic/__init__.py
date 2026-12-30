"""Small monitoring index. Import neither training runtimes nor plate images during a poll."""

import os
import re
from pathlib import Path

from training import MODELS, OUTPUT
from training.recognition import ONNX_FILES

from .. import modified, read

SUPPORTED = ("cnn_ctc", "spatial_attention", "svtr")
CACHE = Path(os.environ.get("HIGGS_DIAGNOSTICS_ROOT", OUTPUT / "diagnostics"))
SCHEMA = 4


def published():
    for model in SUPPORTED:
        folder = MODELS / "recognition" / model
        meta = read(folder / "source.json")
        if meta.get("artifacts", {}).get(ONNX_FILES[model]) and (folder / ONNX_FILES[model]).is_file():
            yield dict(
                run="published-" + model,
                model=model,
                published=True,
                phase="已发布",
                updated=modified(folder / "source.json"),
                label=meta.get("run") or model,
            )


def binding(name, root=OUTPUT):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
        return None
    if name.startswith("published-"):
        model = name.removeprefix("published-")
        if model not in SUPPORTED:
            return None
        folder = MODELS / "recognition" / model
        meta = read(folder / "source.json")
    else:
        folder = root / name
        if folder.is_symlink() or (folder / "run.json").is_symlink():
            return None
        meta = read(folder / "run.json")
        model = meta.get("args", {}).get("recognizer")
        if model not in SUPPORTED:
            return None
        folder = folder / "models"
    path = folder / ONNX_FILES[model]
    digest = (meta.get("artifacts") or {}).get(path.name)
    if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
        return None
    if folder.is_symlink() or path.is_symlink() or not path.is_file():
        return None
    return model, path, digest


def state(row, root=OUTPUT):
    if row["model"] not in SUPPORTED:
        return None
    item = binding(row["run"], root)
    if not item:
        return {"state": "unavailable" if row["phase"] == "已完成" else "waiting"}
    model, _, digest = item
    folder = CACHE / digest
    info = read(folder / "status.json")
    valid = info.get("schema") == SCHEMA and info.get("digest") == digest and info.get("model") == model
    status = info.get("state") if valid else None
    if status == "ready" and (folder / "report.json").is_file():
        return dict(state=status, revision=modified(folder / "status.json"), digest=digest)
    if status in ("building", "failed"):
        return dict(state=status, seen=info.get("seen"))
    return dict(state="queued" if row["phase"] in ("已完成", "已发布") else "waiting")


def report(name, root=OUTPUT):
    item = binding(name, root)
    if not item:
        return None
    model, _, digest = item
    folder = CACHE / digest
    path = folder / "report.json"
    if folder.is_symlink() or path.is_symlink():
        return None
    data = read(path)
    if data.get("schema") == SCHEMA and data.get("digest") == digest and data.get("model") == model:
        return data
