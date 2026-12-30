"""Read completed scores, optional offline diagnostics and live counters separately."""

import re

from training import OUTPUT
from training.evaluation import SOURCES

from . import read


def report_file(folder):
    return folder / "diagnostics.json"


def diagnostics(name, root=OUTPUT):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
        return None
    folder = root / name
    path = report_file(folder)
    if folder.is_symlink() or path.is_symlink() or path.parent.is_symlink():
        return None
    meta = read(folder / "run.json")
    digest = meta.get("artifacts", {}).get("recog_spatial_attention.onnx")
    if not digest or meta.get("args", {}).get("recognizer") != "spatial_attention":
        return None
    report = read(path)
    if report.get("schema") == 2 and report.get("model") == digest and report.get("samples"):
        return report
    return None


def evaluation(folder, meta, tested):
    if not meta["args"].get("formal"):
        return None
    directory = folder / "benchmarks/v2"
    order = ["internal", *SOURCES]
    done = {t["source"] for t in tested}
    ref = read(directory / "reference.json").get("counts", {})
    acceptance = read(folder / "acceptance.json").get("status")
    stage = next((s for s in order if s not in done), "reference" if not ref else "acceptance")
    if acceptance in ("ready", "awaiting_review", "failed") and stage == "acceptance":
        stage = "done"
    else:
        acceptance = None
    data = meta.get("data") or {}
    n = data.get("recognition", data).get("test", {}).get("plates")
    budget = n if stage in ("internal", "reference") else None
    result = dict(order=order, stage=stage, budget=budget, acceptance=acceptance)
    if ref:
        result["reference"] = dict(
            plates=ref["plates"], exact=ref.get("repeat_exact", 0) + ref.get("no_repeat_exact", 0)
        )
    live = read(folder / "evaluation-progress.json")
    if live.get("source") == stage:
        seen, exact, total = (live.get(k) for k in ("seen", "exact", "budget"))
        if all(type(k) is int for k in (seen, exact, total)) and 0 <= exact <= seen <= total and total:
            result.update(seen=seen, exact=exact, budget=total)
    return result
