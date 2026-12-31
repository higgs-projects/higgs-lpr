"""Read-only snapshots of recognition runs. No access to training images or torch weights."""

import fcntl
import json
import math
import re
import time
from itertools import chain
from pathlib import Path

from training import OUTPUT

SOURCE_NAMES = ("ccpd2019", "ccpd2020", "crpd", "cblprd")
PROGRESS = re.compile(r"^(\w+) (?:[A-Z] )?(\d+) (\d+) / (\d+) loss=(\d+\.\d+) (\d+\.\d+) plates/s$", re.MULTILINE)
FEATURES = re.compile(r"^clearlpr (train|val) features (\d+) \S+$", re.MULTILINE)
GPU = re.compile(r"^\S+ (?:[\w.-]+ )?GPU (\d+) GPU-[\da-fA-F-]+", re.MULTILINE)
FIELDS = ("epoch", "trained", "loss", "seconds", "plates", "exact", "province_accuracy",
          "color_accuracy", "non_wan_accuracy", "prefix_macro_accuracy", "province_macro_accuracy")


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


def run_folder(root, name):
    """Resolve a run or a single group~run identifier without following directory links."""
    parts = name.split("~")
    if len(parts) > 2:
        return None
    folder = root
    for part in parts:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", part):
            return None
        folder = folder / part
        if folder.is_symlink():
            return None
    return None if (folder / "run.json").is_symlink() else folder


def run_args(meta):
    if "args" in meta:
        return meta["args"]
    # Read-only adapter for existing queue snapshots that predate shared profiles.
    study = meta.get("study")
    if not study or not meta.get("arm") or meta.get("recognizer") not in study.get("models", ()):
        return {}
    return dict(action="train", target="recognition", recognizer=meta["recognizer"],
                recognition_epochs=study["epochs"], recognition_batch=study["batch"],
                recognition_device=study.get("device", "cuda"), seed=study.get("seed"),
                recipe=dict(name=meta["arm"], sampling=meta.get("sampling", {})))


def progress(log, name):
    try:
        with log.open("rb") as stream:
            size = stream.seek(0, 2)
            stream.seek(0)
            head = stream.read(4096).split(b"\n", 1)[0] if size > 65536 else b""
            stream.seek(max(0, size - 65536))
            text = (head + b"\n" + stream.read()).decode("utf-8", "replace").strip()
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
    return text, batches[-60:]


def live_batches(data):
    """Return numeric metrics only. Never pass arbitrary log or sidecar contents to the client."""
    keys = ("epoch", "seen", "budget", "loss", "speed")
    return [
        {k: b[k] for k in keys}
        for b in data.get("batches", [])[-60:]
        if isinstance(b, dict)
        and all(isinstance(b.get(k), (int, float)) and math.isfinite(b[k]) for k in keys)
        and 0 < b["seen"] <= b["budget"] and b["epoch"] > 0
    ]


def feature_progress(meta, text, live, training_started):
    # Older trainers log counts before a split ends. Infer completion only on a stage transition.
    history = {split: int(n) for split, n in FEATURES.findall(text)}
    data = meta.get("data") or {}
    splits = data.get("recognition", data)
    sample = meta.get("sampling") or {}
    totals = {s: splits.get(s, {}).get("plates") for s in ("train", "val")}
    if "real" in sample:
        totals["train"] = sample["real"] + (sample.get("synthetic") or 0)
    elif meta["args"].get("recognition_prefix_cap") or meta["args"].get("cblprd"):
        totals["train"] = None
    features = {}
    for split in ("train", "val"):
        item = live.get("features", {}).get(split, {})
        seen = item.get("seen", history.get(split))
        if type(seen) is not int or seen < 0:
            continue
        done = item.get("done") is True
        total = seen if done else totals[split]
        if total and total < seen:
            total = None
        if not item and (training_started or (split == "train" and "val" in history)):
            done = True
            seen = total or seen
        seconds = item.get("seconds")
        speed = seen / seconds if isinstance(seconds, (float, int)) and seconds > 0 else None
        features[split] = dict(seen=seen, budget=total, done=done, speed=speed)
    return features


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
            score = dict(source=key, plates=total["plates"], exact=total["exact"])
            if item.get("subsets"):
                score["subsets"] = {
                    name: {k: counts[k] for k in ("plates", "exact")}
                    for name, counts in item["subsets"].items()
                }
            result.append(score)
    internal = read(folder / "test.json")
    n, exact = internal_counts(internal.get("counts", {}))
    if n:
        score = dict(source="internal", plates=n, exact=exact)
        subsets = {}
        for name, group in internal.get("subsets", {}).items():
            plates, correct = internal_counts(group.get("counts", {}))
            if plates:
                subsets[name] = dict(plates=plates, exact=correct)
        if subsets:
            score["subsets"] = subsets
        result.append(score)
    return result


def paired_scores(folder):
    """Read only the exact count and sample size for each scored partition."""
    results = []
    for key in (*SOURCE_NAMES, "weather", "custom"):
        data = read(folder / f"{key}.json")
        for row in data.get("metrics", []):
            if row[:2] == ["汇总", "全部"] and len(row) >= 7:
                total, rate = row[2], row[6]
                # Percentages have five decimals, unique to one count below ten million.
                if type(total) is int and 0 < total < 10_000_000 and isinstance(rate, (int, float)) and 0 <= rate <= 100:
                    results.append(dict(source=key, plates=total, exact=round(rate * total / 100)))
                break
    return results


def snapshot(folder, now):
    from .reports import evaluation, scene_scores

    meta = read(folder / "run.json")
    args = run_args(meta)
    meta["args"] = args
    if args.get("action") != "train" or args.get("target") not in ("recognition", "both"):
        return None
    model = args["recognizer"]
    rec = folder / "recognition"
    log = folder.parent / (folder.name + ".log")
    # A server may have only a pinned historical run.json for comparison.
    if not rec.exists() and not log.exists() and "artifacts" in meta:
        return None
    text, batches = progress(log, model)
    gpu = GPU.search(text)
    live = read(rec / "progress.json") if model == "clearlpr" else {}
    batches = live_batches(live) or batches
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
            rec / "progress.json",
            rec / "last.pt",
            folder / "test.json",
            folder / "evaluated",
            folder / "trained",
            folder / "scores",
            folder / "evaluation-progress.json",
            folder / "benchmarks/v2/reference.json",
            folder / "acceptance.json",
            *folder.glob("benchmarks/**/*.province.json"),
            rec / "color.json",
            folder / "run.json",
        )
    )
    goal = args["recognition_epochs"]
    completed = epochs[-1]["epoch"] if epochs else 0
    current = batches[-1] if batches and batches[-1]["epoch"] > completed else None
    features = feature_progress(meta, text, live, completed or current) if model == "clearlpr" else {}
    extracting = next((s for s, f in features.items() if not f["done"]), None)
    tested = scores(folder)
    if not tested and (folder / "scores").is_dir():
        tested = paired_scores(folder / "scores")
    status = evaluation(folder, meta, tested)
    independent = False
    if status is None and not tested and completed >= goal and meta.get("artifacts"):
        tested, reported = scene_scores(folder, meta, validation.get("selected"))
        independent = bool(tested)
        last = max(last, reported)
    finished = independent or (status is not None and status["stage"] == "done")
    if text.endswith("finished") or finished or (folder / "evaluated").is_file():
        phase = "已完成"
    elif "Traceback (most recent call last)" in text or text.endswith("stopped on error"):
        phase = "运行异常"
    elif tested or (folder / "models").is_dir() or (folder / "trained").is_file():
        phase = "评测中"
    elif completed >= goal:
        phase = "颜色训练与导出" if args.get("color") else "导出中"
    elif extracting:
        phase = "提取训练特征" if extracting == "train" else "提取验证特征"
    elif current and current["seen"] == current["budget"]:
        phase = "验证中"
    elif current or completed:
        phase = "训练中"
    else:
        phase = "准备中"
    if now - last > 300 and phase not in ("已完成", "运行异常"):
        # Formal jobs can spend several minutes evaluating one source without writing logs.
        if not held(folder.parent / ".locks" / f"run-{folder.name}.lock"):
            phase = "等待更新"
    recipe = args.get("recipe")
    recipe = recipe if isinstance(recipe, dict) else {}
    sampling = recipe.get("sampling") or {}
    return dict(
        run=folder.name,
        recipe=recipe.get("name") or Path(recipe.get("path") or "").stem,
        sampling=sampling.get("strategy"),
        budget=sampling.get("samples_per_epoch"),
        seed=args.get("seed"),
        guidance=bool(args.get("svtr_guidance")),
        exported=bool(meta.get("artifacts")),
        model=model,
        device=args.get("recognition_device"),
        gpu=int(gpu[1]) if gpu else None,
        features=features,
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
        independent=independent,
        evaluation=status,
    )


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


def dashboard(root=OUTPUT):
    data = []
    for path in chain(root.glob("*/run.json"), root.glob("*/*/run.json")):
        name = "~".join(path.parent.relative_to(root).parts)
        if run_folder(root, name) != path.parent:
            continue
        try:
            row = snapshot(path.parent, time.time())
        except (KeyError, ValueError, TypeError, IndexError, AttributeError):
            continue
        if row:
            row["run"] = name
            data.append(row)
    parents = {r["parent"] for r in data}
    for row in data:
        if row["run"] in parents and row["phase"] == "等待更新":
            row["phase"] = "已另行续训"
    data.sort(key=lambda r: -r["updated"])
    from .diagnostic import published, state

    services = list(published()) if root == OUTPUT else []
    for row in [*data, *services]:
        row["analysis"] = state(row, root)
    return {"runs": data, "published": services}


def runs(root=OUTPUT):
    return dashboard(root)["runs"]
