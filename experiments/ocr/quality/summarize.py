"""Validate frozen denominators, then group identical test records without model-dependent filtering."""

import csv
from collections import Counter, defaultdict

import numpy as np

from training import PROVINCES, file_sha256
from training.artifacts import read, verify, write_json
from training.recognition import ONNX_RECOGNIZERS

from . import BASE, MODELS, OUT, ROOT, SOURCES
from .grade import LEVELS, TAGS, TIMES, grade
from .scan import FEATURES, LIGHT, reference

META = ("line", "plate_index", "sha256", "truth", "subset", "valid")
COLUMNS = (*META, "source", "period", "level", "tags", "score", *MODELS)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def paired(key, folder=OUT, preview=False):
    path = folder / f"{key}.csv"
    ref = next(x for x in rows(BASE / "protocol.csv") if x["source"] == key)
    spec = read(ROOT / "benchmarks" / f"{key}.json")
    if spec["index_sha256"] != ref["index_sha256"] or spec["origin_split"] != ref["split"]:
        raise ValueError("Mismatched protocol")
    verify(BASE / f"{key}.csv", ref["predictions_sha256"])
    lookup = {(r["line"], r["plate_index"]): r for r in rows(BASE / f"{key}.csv")}
    if len(lookup) != int(ref["plates"]):
        raise ValueError("Incomplete controls")
    for r in rows(path):
        old = lookup.pop((r["line"], r["plate_index"]))
        if any(old[k] != r[k] for k in META):
            raise ValueError(f"Changed {key} row {r['line']}")
        r.update(source=key, spatial_attention=old["tuned"], clearlpr=old["original"])
        for k in (*LIGHT, *FEATURES):
            r[k] = float(r[k])
            if not np.isfinite(r[k]):
                raise ValueError("Nonfinite image feature")
        r["period"], r["level"], tags, r["score"] = grade(r)
        r["tags"] = "|".join(tags)
        yield r
    if lookup and not preview:
        raise ValueError(f"Missing {len(lookup)} predictions")


def collect(key, folder=OUT, preview=False):
    path = folder / f"{key}.graded.csv"
    with path.with_suffix(".tmp").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(paired(key, folder, preview))
    path.with_suffix(".tmp").replace(path)
    records = list(rows(path))
    valid = np.array([r["valid"] == "1" for r in records])
    truth = np.array([r["truth"] for r in records])
    prefix = truth.astype("U1")
    wan = prefix == "皖"
    swapped = np.array(["川" + s[1:] for s in truth])
    known = np.isin(prefix, list(PROVINCES))
    number_lengths = np.char.str_len(truth)
    counts = {}
    for net in MODELS:
        full = reference(key, net)
        pred = np.array([r[net] for r in records])
        text = pred.astype("U1")
        lengths = np.char.str_len(pred)
        alphabet = set(ONNX_RECOGNIZERS[net].alphabet[1:])
        eligible = valid & np.array([set(s) <= alphabet for s in truth])
        correct = valid & (truth == pred)
        first = valid & (prefix == text)
        short = valid & (lengths < number_lengths)
        long = valid & (lengths > number_lengths)
        if not preview:
            check = dict(
                plates=len(records),
                evaluated=int(valid.sum()),
                exact=int(correct.sum()),
                prefix_correct=int((eligible & first).sum()),
                wrong_length=int((eligible & (short | long)).sum()),
            )
            for k, v in check.items():
                if v != full["total"].get(k, 0):
                    raise ValueError((key, net, k, v, full["total"].get(k)))
        confusion = valid & wan & (text == "川")
        isolated = confusion & (pred == swapped)
        counts[net] = np.stack([correct, first, first & known, short, long, confusion, isolated], axis=1)
    print(key, len(records), "verified" if not preview else "preview", flush=True)
    level = np.array([r["level"] for r in records])
    time = np.array([r["period"] for r in records])
    tags = {tag: np.array([tag in r["tags"].split("|") for r in records]) for tag in TAGS}
    unique = np.zeros(len(records), bool)
    seen = set()
    for i, r in enumerate(records):
        link = r["sha256"], r["plate_index"], r["truth"]
        if link not in seen:
            unique[i] = True
            seen.add(link)
    details = []

    def add(weights, dimension, group, period, mask):
        n = int(mask.sum())
        if not n:
            return
        base = dict(
            source=key,
            weights=weights,
            dimension=dimension,
            group=group,
            period=period,
            n=n,
            evaluated=int((valid & mask).sum()),
            provinces=int((mask & valid & known).sum()),
        )
        base["wan"] = int((mask & valid & wan).sum())
        for net, flags in counts.items():
            whole, first, province, short, long, confused, isolated = flags[mask].sum(axis=0).tolist()
            details.append(
                dict(
                    **base,
                    model=net,
                    correct=whole,
                    first=first,
                    province_correct=province,
                    short=short,
                    long=long,
                    wrong_length=short + long,
                    wan_chuan=confused,
                    wan_chuan_only=isolated,
                )
            )

    for weight, mask in [("official", np.ones(len(records), bool)), ("unique", unique)]:
        add(weight, "protocol", "all", "all", mask)
        mask = mask & valid
        for period in ("all", *TIMES):
            selected = mask if period == "all" else mask & (time == period)
            add(weight, "overall", "all", period, selected)
            for g in LEVELS:
                add(weight, "level", g, period, selected & (level == g))
            for t, tag in tags.items():
                add(weight, "type", t, period, selected & tag)
    return details


def combine(groups):
    pooled = defaultdict(Counter)
    by = ("weights", "dimension", "group", "period", "model")
    sums = (
        "n",
        "evaluated",
        "provinces",
        "correct",
        "first",
        "province_correct",
        "short",
        "long",
        "wrong_length",
        "wan",
        "wan_chuan",
        "wan_chuan_only",
    )
    for r in groups:
        if r["source"] != "cblprd":
            pooled[tuple(r[k] for k in by)].update({k: r[k] for k in sums})
    records = groups + [dict(source="real", **dict(zip(by, key)), **agg) for key, agg in pooled.items()]
    for r in records:
        r["plate_rate"] = r["correct"] / r["n"]
        r["first_rate"] = r["first"] / r["n"]
        r["province_rate"] = r["province_correct"] / r["provinces"] if r["provinces"] else None
        r["wan_chuan_rate"] = r["wan_chuan"] / r["wan"] if r["wan"] else None
        r["length_error"] = r["wrong_length"] / r["evaluated"] if r["evaluated"] else None
    return records


def summarize(folder=OUT, preview=False):
    all_rows = []
    hashes = {}
    for key in SOURCES:
        path = folder / f"{key}.csv"
        if not path.exists() and preview:
            continue
        hashes[key] = file_sha256(path)
        all_rows.extend(collect(key, folder, preview))
    records = combine(all_rows)
    with (folder / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    write_json(folder / "metrics.json", dict(preview=preview, inputs=hashes, records=records))
    return records


if __name__ == "__main__":
    summarize()
