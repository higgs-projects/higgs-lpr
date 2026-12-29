"""Combine queue locks, stage markers and experiment plans without importing the trainers."""

import fcntl
import re

from . import SOURCE_NAMES, progress, read

ID = re.compile(r"[a-zA-Z0-9_-]+")
VISION_ARMS = ("attention", "last", "full")


def held(path):
    # Never create a lock file or wait for the training process.
    try:
        with path.open("rb") as stream:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        pass
    return False


def legacy_status(folder):
    """The original unfreezing study only writes a queue log."""
    text, _ = progress(folder / "queue.log", "")
    lines = text.splitlines()
    if lines and lines[-1].startswith("exit=0 "):
        lines.pop()
    last = lines[-1] if lines else ""
    if last == "All image-level experiments finished":
        return {"state": "complete"}
    if (
        last.startswith("exit=")
        or "Traceback (most recent call last)" in text.rsplit("Verified source snapshot", 1)[-1]
    ):
        return {"state": "failed"}
    match = re.fullmatch(r"(Training|Evaluating) ([\w-]+)", last)
    if match:
        return {"state": match[1].lower(), "run": match[2]}
    return {"state": "verifying"} if text else {}


def groups(folder, plan):
    networks = plan.get("networks", [])
    if networks:
        # A is a baseline evaluation, not another training run.
        return [
            dict(run=f"{folder.name}-{net.replace('_', '-')}-{arm.lower()}", network=net, arm=arm)
            for net in networks
            for arm in plan["arms"]
            if arm != "A"
        ]
    study = plan.get("study", {})
    arms = study.get("arms", VISION_ARMS if "previous" in study else ())
    return [dict(run=f"{folder.name}-{arm}", network="spatial_attention", arm=arm) for arm in arms]


def queue(folder, rows, *, worker=False):
    plan = read(folder / "plan.json") or read(folder / "run.json")
    key = folder.name
    if worker:
        key = f"{folder.parent.parent.name}-{folder.name}"
        jobs = [dict(run=key, network="spatial_attention", arm=folder.name)]
    else:
        jobs = groups(folder, plan)
    status = read(folder / "status.json") or legacy_status(folder)
    step = status.get("state")
    if step in ("failed", "complete"):
        state = step
    elif held(folder / "queue.lock"):
        state = "waiting" if step == "waiting" else "running"
    else:
        state = "interrupted" if step and step != "planned" else "planned"

    network = status.get("network")
    arms = status.get("arms", [])
    arm = status.get("arm") or (arms[0] if step == "evaluating" and len(arms) == 1 else None)
    current = key if worker else status.get("run")
    if not current and arm:
        current = next(
            (
                item["run"]
                for item in jobs
                if item["arm"] == arm and (not network or item["network"] == network)
            ),
            None,
        )
    if current not in {item["run"] for item in jobs}:
        current = None
    row = rows.get(current)
    if row and row["phase"] != "已完成":
        if state == "running" and step in ("training", "evaluating"):
            if step == "evaluating" or row["phase"] in ("等待更新", "运行异常"):
                row["phase"] = "评测中" if step == "evaluating" else "训练中"
        elif state in ("failed", "interrupted"):
            row["phase"] = "运行异常" if state == "failed" else "已中断"

    after = status.get("after") or plan.get("after") or plan.get("study", {}).get("previous")
    return dict(
        key=key,
        gpu=status.get("gpu"),
        state=state,
        step=step,
        after=after if after and ID.fullmatch(after) else None,
        jobs=jobs,
        current=current,
        network=network,
        source=status.get("source") if status.get("source") in (*SOURCE_NAMES, "internal") else None,
    )


def queues(root, runs):
    rows = {r["run"]: r for r in runs}
    items = {}
    for path in sorted([*root.glob("*/queue.lock"), *root.glob("*/workers/*/queue.lock")]):
        folder = path.parent
        if not any((folder / f).is_file() for f in ("start.sh", "plan.json", "status.json")):
            continue
        try:
            item = queue(folder, rows, worker=folder.parent != root)
            items[item["key"]] = item
        except (KeyError, ValueError, TypeError, AttributeError, IndexError):
            continue
    # Order by dependencies, including while one of the plans is being written.
    result = []
    while items:
        key = next((key for key, item in items.items() if item["after"] not in items), next(iter(items)))
        item = items.pop(key)
        if item["state"] == "waiting" and any(
            p["key"] == item["after"] and p["state"] in ("failed", "interrupted") for p in result
        ):
            item["state"] = "blocked"
        result.append(item)
    return result
