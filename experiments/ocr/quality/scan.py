"""Extract label-independent image features and native ONNX reads, one decode per scene."""

import csv
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import batched

import cv2
import numpy as np

from training import MODELS as WEIGHTS
from training import OUTPUT
from training.artifacts import read, verify
from training.benchmark import load_image, targets
from training.data.library.storage import archive
from training.inference import RecognitionModel, rectify

from . import OUT, ROOT, SOURCES


def reference(key, net):
    name = {"cnn_ctc_ref": "cnn_ctc", "clearlpr": "spatial_attention"}.get(net)
    if name:
        return read(OUTPUT / f"ocr-05/baselines/{name}/A/{key}.json")
    return read(OUTPUT / f"ocr-05-{net.replace('_', '-')}-d/benchmarks/{key}.province.json")


def quantiles(gray, fractions):
    hist = np.bincount(gray.ravel(), minlength=256)
    return hist.cumsum().searchsorted(np.asarray(fractions) * gray.size).tolist()


def lighting(scene):
    small = cv2.resize(scene, (128, 96), interpolation=cv2.INTER_LINEAR)
    y = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    top = y[:32]
    return [
        y.mean(),
        y.std(),
        *quantiles(y, [0.1, 0.5, 0.9, 0.99]),
        (y < 40).mean(),
        (y > 225).mean(),
        top.mean(),
        (top < 35).mean(),
        (top > 140).mean(),
        cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1].mean(),
    ]


def signals(crop, quad, scene):
    if quad is None:
        h, w = scene.shape[:2]
    else:
        a, b, c, d = quad
        w = (math.dist(a, b) + math.dist(c, d)) / 2
        h = (math.dist(b, c) + math.dist(a, d)) / 2
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)[5:-5, 6:-6]
    f = gray.astype("f")
    low, high = quantiles(gray, [0.05, 0.95])
    g = cv2.GaussianBlur(f, (3, 3), 0.65)
    blur = cv2.GaussianBlur(f, (7, 7), 1.45)
    features = [
        w,
        h,
        gray.mean(),
        gray.std(),
        low,
        high,
        (gray >= 248).mean(),
        (gray < 8).mean(),
        cv2.Laplacian(f, cv2.CV_32F).std(),
        (f - g).std(),
    ]
    for axis in [1, 0]:
        diff = np.diff(f, axis=axis)
        d = np.diff(g, axis=axis)
        db = np.diff(blur, axis=axis)
        features += [diff.std(), d.std(), db.std(), np.diff(d, axis=axis).std()]
    # Phase-locked 8 px block discontinuities on the original (unwarped) plate region.
    if quad is None:
        x, y, r, b = 0, 0, w, h
    else:
        x, y, pw, ph = cv2.boundingRect(np.int32(quad))
        r, b = x + pw, y + ph
        x, y = max(x, 0), max(y, 0)
    roi = cv2.cvtColor(scene[y:b, x:r], cv2.COLOR_BGR2GRAY)
    jumps = []
    for axis, offset in [(1, x), (0, y)]:
        vals = np.abs(np.diff(roi.astype("f"), axis=axis)).mean(axis=1 - axis)
        boundary = (np.arange(len(vals)) + offset + 1) % 8 == 0
        jumps.append((vals[boundary].mean() + 1) / (vals[~boundary].mean() + 1) if boundary.sum() >= 4 else 1)
    return features + jumps


LIGHT = "mean std p10 median p90 p99 dark bright top top_dark top_bright saturation".split()
FEATURES = "width height intensity contrast low high white black lap residual dx gx bx hx dy gy by hy gridx gridy".split()


def scan(key, models, pool):
    started = time.monotonic()
    spec = read(ROOT / "benchmarks" / f"{key}.json")
    index = ROOT / "datasets" / key / "index.jsonl"
    assert spec == read(ROOT / "metadata/release.json")["benchmarks"][key]
    verify(index, spec["index_sha256"])
    for net, m in models.items():
        ref = reference(key, net)
        assert ref["index_sha256"] == spec["index_sha256"] and not ref["limited"]
        verify(m.path, ref["recognition_sha256"])
    jobs = {}
    with index.open() as f:
        for line, raw in enumerate(f, 1):
            r = json.loads(raw)
            if r["origin_split"] != spec["origin_split"]:
                continue
            identity = (r["sha256"], str(r["plates"]))
            jobs.setdefault(identity, (r, []))[1].append((line, r["subset"], r.get("time_of_day", "unknown")))
    assert sum(len(refs) for _, refs in jobs.values()) == spec["images"]
    z = archive(ROOT / "originals", key)
    ordered = sorted(jobs.values(), key=lambda job: z.getinfo(job[0]["member"]).header_offset)

    def process(job):
        r, refs = job
        im = load_image(ROOT, key, r)
        light = lighting(im) if im is not None and key != "cblprd" else [-1] * len(LIGHT)
        _, valid = targets(r, im)
        rows = []
        for j, p in enumerate(r["plates"]):
            q = p.get("corners")
            ok = (p["number"], q) in valid
            values = [-1] * len(FEATURES)
            predictions = [""] * len(models)
            if ok:
                small = rectify(im, q, (168, 48)) if q else cv2.resize(im, (168, 48))
                values = signals(small, q, im)
                predictions = [m.read(small)[0] for m in models.values()]
            metrics = [round(float(v), 5) for v in light + values]
            for line, subset, tod in refs:
                rows.append([line, j, r["sha256"], subset, tod, p["number"], int(ok), *predictions, *metrics])
        return rows

    out = OUT / f"{key}.csv"
    columns = [
        "line",
        "plate_index",
        "sha256",
        "subset",
        "time_of_day",
        "truth",
        "valid",
        *models,
        *LIGHT,
        *FEATURES,
    ]
    count = 0
    start = 0
    previous = out.with_suffix(".resume")
    with out.with_suffix(".part").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        if previous.exists():
            # Only reuse whole jobs, including every plate and cross-subset occurrence.
            with previous.open(newline="") as prior:
                reader = csv.reader(prior)
                assert next(reader) == columns
                for r, refs in ordered:
                    items = []
                    for j, p in enumerate(r["plates"]):
                        for line, subset, tod in refs:
                            entry = next(reader, None)
                            if not entry or len(entry) != len(columns):
                                break
                            assert entry[:6] == [str(line), str(j), r["sha256"], subset, tod, p["number"]]
                            items.append(entry)
                    if len(items) != len(refs) * len(r["plates"]):
                        break
                    writer.writerows(items)
                    count += len(items)
                    start += 1
            print(key, "resumed", start, count, flush=True)
        for i, batch in enumerate(batched(ordered[start:], 256)):
            for rows in pool.map(process, batch):
                count += len(rows)
                writer.writerows(rows)
            if i % 8 == 0:
                f.flush()
                print(
                    key,
                    min(start + (i + 1) * 256, len(ordered)),
                    len(ordered),
                    count,
                    round(time.monotonic() - started, 1),
                    flush=True,
                )
    assert count == spec["plates"]
    out.with_suffix(".part").replace(out)
    print(key, "complete", count, round(time.monotonic() - started, 1), flush=True)


if __name__ == "__main__":
    import sys

    cv2.setNumThreads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    models = {
        k: RecognitionModel(
            WEIGHTS if k == "cnn_ctc_ref" else OUTPUT / f"ocr-05-{k.replace('_', '-')}-d/models",
            recognizer=k,
            threads=1,
        )
        for k in ("cnn_ctc", "svtr", "cnn_ctc_ref")
    }
    with ThreadPoolExecutor(max_workers=int(os.getenv("QUALITY_WORKERS", "2"))) as pool:
        for key in sys.argv[1:] or SOURCES:
            if key not in SOURCES:
                raise ValueError(key)
            scan(key, models, pool)
