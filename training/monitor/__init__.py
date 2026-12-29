"""Read-only snapshots of recognition experiments. No access to archives or torch weights."""

import json
import math
import re
import time

from training import OUTPUT

SOURCE_NAMES = ("ccpd2019", "ccpd2020", "crpd", "clpd", "cblprd")
PROGRESS = re.compile(r"^(\w+) (\d+) (\d+) / (\d+) loss=(\d+\.\d+) (\d+\.\d+) plates/s$", re.MULTILINE)
FIELDS = ("epoch", "trained", "loss", "seconds", "plates", "exact", "province_accuracy", "color_accuracy")


def read(path):
    try:
        data = json.loads(path.read_bytes())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def modified(path):
    try:
        return int(path.stat().st_mtime)
    except OSError:
        return 0


def progress(log, name):
    try:
        with log.open("rb") as stream:
            stream.seek(max(0, stream.seek(0, 2) - 65536))
            text = stream.read().decode("utf-8", "replace").rstrip()
    except OSError:
        return "", []
    batches = []
    for model, epoch, seen, budget, loss, speed in PROGRESS.findall(text):
        if model == name and int(budget) > 0:
            batches.append(
                dict(
                    epoch=int(epoch), seen=int(seen), budget=int(budget), loss=float(loss), speed=float(speed)
                )
            )
    return text, batches[-10:]


def scores(folder):
    from training.evaluation import internal_counts

    result = []
    for key in SOURCE_NAMES:
        base = folder / "benchmarks"
        item = (
            read(base / "v2" / f"{key}.province.json")
            or read(base / f"{key}.annotated.province.json")
            or read(base / f"{key}.province.json")
        )
        if item.get("source") == key and item.get("limited") is False:
            total = item["total"]
            result.append(dict(source=key, plates=total["plates"], exact=total["exact"]))
    counts = read(folder / "test.json").get("counts", {})
    n, exact = internal_counts(counts)
    if n:
        result.append(dict(source="internal", plates=n, exact=exact))
    return result


def snapshot(folder, now):
    meta = read(folder / "run.json")
    args = meta.get("args", {})
    if args.get("action") != "train" or args.get("target") not in ("recognition", "both"):
        return None
    model = args["recognizer"]
    rec = folder / "recognition"
    log = folder.parent / (folder.name + ".log")
    # A server may have only a pinned historical run.json for comparison.
    if not rec.exists() and not log.exists() and "artifacts" in meta:
        return None
    text, batches = progress(log, model)
    validation = read(rec / "validation.json")
    epochs = [
        {k: v for k in FIELDS if isinstance(v := row.get(k), (int, float)) and math.isfinite(v)}
        for row in validation.get("epochs", [])
    ]
    last = max(
        modified(p)
        for p in (
            log,
            rec / "validation.json",
            rec / "last.pt",
            folder / "test.json",
            *folder.glob("benchmarks/**/*.province.json"),
            rec / "color.json",
            folder / "run.json",
        )
    )
    goal = args["recognition_epochs"]
    completed = epochs[-1]["epoch"] if epochs else 0
    current = batches[-1] if batches and batches[-1]["epoch"] > completed else None
    tested = scores(folder)
    if text.endswith("finished") or (len(tested) == 6 and completed == goal):
        phase = "已完成"
    elif "Traceback (most recent call last)" in text or text.endswith("stopped on error"):
        phase = "运行异常"
    elif now - last > 300:
        phase = "等待更新"
    elif tested or (folder / "models").is_dir():
        phase = "评测中"
    elif completed >= goal:
        phase = "颜色训练与导出" if args.get("color") else "导出中"
    elif current or completed:
        phase = "训练中"
    else:
        phase = "准备中"
    return dict(
        run=folder.name,
        model=model,
        device=args.get("recognition_device"),
        batch=args.get("recognition_batch"),
        goal=goal,
        phase=phase,
        updated=last,
        saved=modified(rec / "last.pt"),
        parent=meta.get("recovery", {}).get("parent"),
        restart_epoch=meta.get("recovery", {}).get("after_epoch"),
        selected=validation.get("selected"),
        epochs=epochs,
        current=current,
        batches=batches,
        tests=tested,
    )


def dashboard(root=OUTPUT):
    from .queues import queues

    data = []
    for path in root.glob("*/run.json"):
        try:
            row = snapshot(path.parent, time.time())
        except (KeyError, ValueError, TypeError, IndexError, AttributeError):
            continue
        if row:
            data.append(row)
    parents = {r["parent"] for r in data}
    for row in data:
        if row["run"] in parents and row["phase"] == "等待更新":
            row["phase"] = "已另行续训"
    data.sort(key=lambda r: -r["updated"])
    return {"runs": data, "queues": queues(root, data)}


def runs(root=OUTPUT):
    return dashboard(root)["runs"]
