"""Join each new OCR output to the frozen, same-image module-swap predictions."""

import csv
from statistics import mean

import numpy as np

from training import OUTPUT, PROVINCES, file_sha256
from training.artifacts import read, verify, write_json
from training.benchmark import benchmark
from training.evaluation import SOURCES
from training.recognition import ONNX_FILES

from . import ARMS, ROOT

BASE = OUTPUT / "ocr-05/module-swap"
REFS = ("original", "tuned", "context")
LABELS = dict(
    original="ClearLPR",
    tuned="微调 D",
    context="D 换回上下文",
    frozen="冻结上下文",
    slow="低学习率",
    isolated="首字独立",
    gated="首字门控",
)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def protocol(library):
    specs = {r["source"]: r for r in rows(BASE / "protocol.csv")}
    if set(specs) != set(SOURCES):
        raise ValueError("Missing public source")
    for key, ref in specs.items():
        verify(BASE / f"{key}.csv", ref["predictions_sha256"])
        spec = read(library / "benchmarks" / f"{key}.json")
        if (spec["index_sha256"], spec["origin_split"], spec["plates"]) != (
            ref["index_sha256"],
            ref["split"],
            int(ref["plates"]),
        ):
            raise ValueError(f"Different source split: {key}")
    return specs


def references(key):
    return sorted(rows(BASE / f"{key}.csv"), key=lambda r: (int(r["line"]), int(r["plate_index"])))


def evaluate(library, run, key, output):
    output.mkdir(exist_ok=True, parents=True)
    path = output / f"{key}.province.json"
    preds = output / f"{key}.csv"
    if path.exists():
        previous = read(path)
        verify(preds, previous["prediction_sha256"])
        verify(run / "models" / ONNX_FILES["spatial_attention"], previous["recognition_sha256"])
        return
    records = references(key)
    refs = iter(records)
    with preds.with_suffix(".part").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["line", "plate_index", "prediction"])

        def capture(row, outputs):
            valid = iter(outputs)
            for i, plate in enumerate(row["plates"]):
                ref = next(refs)
                if (ref["sha256"], int(ref["plate_index"]), ref["truth"]) != (
                    row["sha256"],
                    i,
                    plate["number"],
                ):
                    raise ValueError("Paired evaluation identity changed")
                pred = ""
                if int(ref["valid"]):
                    number, pred = next(valid)
                    if number != ref["truth"]:
                        raise ValueError("Changed crop eligibility")
                writer.writerow([ref["line"], i, pred])
            if next(valid, None) is not None:
                raise ValueError("Extra crop")

        report = benchmark(
            library,
            key,
            run / "models",
            recognizer="spatial_attention",
            workers=6,
            by_province=True,
            layout="raw",
            on_predictions=capture,
        )
        if next(refs, None) is not None or len(records) != report["total"]["plates"]:
            raise ValueError("Incomplete benchmark")
    preds.with_suffix(".part").replace(preds)
    report["prediction_sha256"] = file_sha256(preds)
    write_json(path, report)
    print(key, report["total"]["exact"], "/", len(records), flush=True)


def ratio(n, d):
    return n / d if d else None


def table(key, runs, *, compare_against=REFS):
    refs = references(key)
    truth = np.array([r["truth"] for r in refs])
    valid = np.array([r["valid"] == "1" for r in refs])
    preds = {a: np.array([r[a] for r in refs]) for a in REFS}
    for arm, run in runs.items():
        folder = run / "benchmarks"
        report = read(folder / f"{key}.province.json")
        path = folder / f"{key}.csv"
        verify(path, report["prediction_sha256"])
        data = rows(path)
        if any(
            (r["line"], r["plate_index"]) != (p["line"], p["plate_index"])
            for r, p in zip(refs, data, strict=True)
        ):
            raise ValueError("Prediction row order changed")
        preds[arm] = np.array([r["prediction"] for r in data])
        if np.count_nonzero(valid & (preds[arm] == truth)) != report["total"]["exact"]:
            raise ValueError("Whole-plate counts disagree")
    province = truth.astype("U1")
    known = np.isin(province, list(PROVINCES))
    other = known & ~np.isin(province, list("皖川"))
    first = {a: p.astype("U1") for a, p in preds.items()}
    correct = {a: (valid & (p == truth), valid & known & (first[a] == province)) for a, p in preds.items()}
    summary, provinces, harm = [], [], []

    def count(mask):
        return int(np.count_nonzero(mask))

    for arm, (exact, prefix) in correct.items():
        identity = dict(source=key, arm=arm)
        row = dict(
            **identity,
            plates=len(truth),
            exact=count(exact),
            accuracy=count(exact) / len(truth),
            prefix_correct=count(prefix),
            province_plates=count(known),
            prefix_accuracy=ratio(count(prefix), count(known)),
        )
        for letter in PROVINCES:
            mask = province == letter
            n = count(mask)
            hits = count(prefix & mask)
            provinces.append(
                dict(
                    **identity,
                    province=letter,
                    plates=n,
                    prefix_correct=hits,
                    prefix_accuracy=ratio(hits, n),
                    exact=count(exact & mask),
                )
            )
        for a, b, name in [("皖", "川", "wan"), ("川", "皖", "chuan")]:
            n = count(province == a)
            mistakes = count((province == a) & (first[arm] == b))
            row.update({name: n, name + "_cross": mistakes, name + "_rate": ratio(mistakes, n)})
        summary.append(row)
        for ref in compare_against:
            if arm == ref:
                continue
            pair = dict(**identity, reference=ref, other=count(other))
            for metric, base, new in zip(("exact", "prefix"), correct[ref], correct[arm], strict=True):
                denom = count(other & base)
                lost = count(other & base & ~new)
                pair.update(
                    {
                        metric + "_denominator": denom,
                        metric + "_lost": lost,
                        metric + "_harm": ratio(lost, denom),
                        metric + "_saved": count(other & ~base & new),
                    }
                )
            harm.append(pair)
    return summary, provinces, harm


def pct(x):
    return "—" if x is None else f"{x:.3%}"


def render(runs):
    summary, provinces, harm = [], [], []
    for key in SOURCES:
        for dst, values in zip((summary, provinces, harm), table(key, runs), strict=True):
            dst.extend(values)
    for name, records in [("summary", summary), ("provinces", provinces), ("harm", harm)]:
        target = ROOT / f"{name}.csv"
        with target.with_suffix(".tmp").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        target.with_suffix(".tmp").replace(target)
    lines = [
        "# SlotContextBlock 交叉对照",
        "",
        f"已完成全量评测 {len(runs)} / {len(ARMS)} 组。按验证集选权重。标注裁图单模型 OCR，含无效样本。",
        "历史 D 含已清理的旧数据。当前四组仅使用公开实拍训练池，组间共享采样和增强。",
        "三库等权均值不含合成验证集。未标注昼夜，不能据此验收昼夜目标。",
        "",
        "[分省首字](provinces.csv) · [双向混淆与分母](summary.csv) · [误伤和救回](harm.csv)",
        "",
        "| 组合 | CCPD2019 | CCPD2020 | CRPD | 三库等权 | CBLPRD 合成 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a in (*REFS, *runs):
        acc = {r["source"]: r["accuracy"] for r in summary if r["arm"] == a}
        real = [acc[k] for k in ("ccpd2019", "ccpd2020", "crpd")]
        lines.append(
            "| " + LABELS[a] + " | " + " | ".join(map(pct, [*real, mean(real), acc["cblprd"]])) + " |"
        )
    lines += [
        "",
        "误伤仅统计真值为皖川以外省份的记录。分母为对照原先读对的条数，分子为其中变错的条数。以下误伤以 D 为对照，其他两组对照见明细。",
    ]
    for key in SOURCES:
        lines += [
            "",
            f"## {key}",
            "",
            "| 组合 | 整牌 | 首字 | 皖→川 | 川→皖 | 首字误伤 | 整牌误伤 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        pairs = {r["arm"]: r for r in harm if r["source"] == key and r["reference"] == "tuned"}
        for r in summary:
            if r["source"] != key:
                continue
            a = r["arm"]
            cross = [f"{r[k + '_cross']}/{r[k]}" if r[k] else "—" for k in ("wan", "chuan")]
            values = [
                LABELS[a],
                pct(r["accuracy"]),
                pct(r["prefix_accuracy"]),
                *cross,
                *[pct(pairs.get(a, {}).get(k + "_harm")) for k in ("prefix", "exact")],
            ]
            lines.append("| " + " | ".join(values) + " |")
    temp = ROOT / "comparison.tmp"
    temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temp.replace(ROOT / "comparison.md")
