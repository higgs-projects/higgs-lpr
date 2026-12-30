"""Generate bounded, digest-bound diagnostics after evaluation, outside training processes."""

import argparse
import fcntl
import json
import os
import random
import time
import traceback
from collections import defaultdict
from pathlib import Path

from training import OUTPUT
from training.artifacts import verify, write_json
from training.data.paths import settings
from training.evaluation import SOURCES
from training.recognition import WEIGHTS

from .. import dashboard, read
from . import CACHE, SCHEMA, SUPPORTED, binding, published, state


def pool(root, dest):
    """Same seeded reservoir across all models. Sample before inspecting any model output."""
    from training.benchmark import official_rows
    from training.data.library import official_index
    from training.data.manifest import check_corners

    release = read(root / "metadata/release.json")["benchmarks"]
    provenance = dict(
        indices={k: release[k]["index_sha256"] for k in SOURCES},
        seed=3912,
        schema=SCHEMA,
    )
    path = dest / "sample.json"
    saved = read(path)
    if saved.get("provenance") == provenance and saved.get("rows"):
        return saved
    rng = random.Random(provenance["seed"])
    selected = defaultdict(list)
    counts = defaultdict(int)
    for source in SOURCES:
        spec = release[source]
        index = official_index(root, source)
        verify(index, spec["index_sha256"])
        for row in official_rows(index, spec["origin_split"]):
            for plate in row["plates"]:
                if not plate.get("number"):
                    continue
                if source != "cblprd":
                    try:
                        check_corners(plate["corners"], row["width"], row["height"])
                    except ValueError:
                        continue
                key = source, row["subset"]
                counts[key] += 1
                limit = 32
                slots = selected[key]
                pos = len(slots) if len(slots) < limit else rng.randrange(counts[key])
                if pos < limit:
                    item = dict(
                        source=source,
                        subset=row["subset"],
                        origin_split=row["origin_split"],
                        sha256=row["sha256"],
                        member=row["member"],
                        truth=plate["number"],
                        quad=plate.get("corners") if source != "cblprd" else None,
                    )
                    if pos == len(slots):
                        slots.append(item)
                    else:
                        slots[pos] = item
    data = dict(provenance=provenance, rows=[r for group in selected.values() for r in group])
    write_json(path, data)
    return data


def build(root, item, folder, progress):
    import cv2
    import torch

    from training.benchmark import load_image
    from training.inference import rectify
    from training.recognition import INPUTS

    from .explain import Explainer
    from .projection import project

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model, path, digest = item
    meta = read(path.parent.parent / "run.json")
    ckpt = path.parent.parent / "recognition" / WEIGHTS[model].name
    expected = (meta.get("checkpoints") or {}).get("recognition")
    if ckpt.is_symlink() or ckpt.parent.is_symlink() or not expected or not ckpt.is_file():
        ckpt = None
    else:
        verify(ckpt, expected)
    explainer = Explainer(model, path, digest, ckpt)
    data = pool(root, folder.parent)
    samples = []
    for row in data["rows"]:
        image = load_image(root, row["source"], row)
        if image is None:
            continue
        crop = rectify(image, row["quad"], explainer.spec.size) if row["quad"] else image
        result = explainer.inspect(crop)
        samples.append(dict(source=row["source"], subset=row["subset"], truth=row["truth"], **result))
        if len(samples) % 100 == 0:
            progress("building", seen=len(samples))
    if not samples:
        raise ValueError("No readable labelled crops")
    project(samples)
    verify(path, digest)
    report = dict(
        schema=SCHEMA,
        model=model,
        digest=digest,
        provenance=data["provenance"],
        size=INPUTS[model].size,
        ctc=explainer.spec.ctc,
        samples=samples,
    )
    output = folder / "report.json"
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    tmp.replace(output)
    progress("ready", count=len(samples))
    print("Ready", model, digest, len(samples), flush=True)


def candidates():
    from ..queues import held

    rows = dashboard()["runs"]
    # Prioritise new formal exports, then published models, then historical experiments.
    for row in [
        *(r for r in rows if r["evaluation"]),
        *published(),
        *(r for r in rows if not r["evaluation"]),
    ]:
        if row["model"] not in SUPPORTED:
            continue
        if not row.get("published"):
            name = row["run"]
            if row["phase"] != "已完成" or not row["tests"] or held(OUTPUT / ".locks" / f"run-{name}.lock"):
                continue
            if row["evaluation"] and row["evaluation"]["stage"] != "done":
                continue
            job = OUTPUT / ".jobs" / name
            if (job / "launch").exists() and not (job / "complete").exists():
                continue
        if state(row)["state"] in ("queued", "building", "failed"):
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--run", help="Only this completed run or published-<model>")
    parser.add_argument("--limit", type=int, default=1, help="Maximum exports per sweep")
    opts = parser.parse_args()
    if opts.limit < 1:
        parser.error("limit must be positive")
    os.umask(0o077)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    CACHE.mkdir(exist_ok=True, parents=True)
    root = settings(root=opts.root).root
    with (CACHE / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        failures = count = 0
        for row in candidates():
            if opts.run and row["run"] != opts.run:
                continue
            model, path, digest = binding(row["run"])
            folder = CACHE / digest
            folder.mkdir(exist_ok=True)
            status = folder / "status.json"
            last = read(status)
            if not opts.run and last.get("state") == "failed" and time.time() - status.stat().st_mtime < 3600:
                continue

            def progress(step, **fields):
                write_json(status, dict(schema=SCHEMA, model=model, digest=digest, state=step, **fields))

            print("Diagnosing", row["run"], flush=True)
            progress("building")
            try:
                build(root, (model, path, digest), folder, progress)
            except Exception:
                failures += 1
                progress("failed")
                traceback.print_exc()
            count += 1
            if count >= opts.limit:
                break
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
