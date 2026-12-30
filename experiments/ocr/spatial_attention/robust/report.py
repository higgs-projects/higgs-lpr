"""Compare the same annotated crops and publish complete arms under the report lock."""

import csv
from statistics import mean

from training import OUTPUT
from training.artifacts import read
from training.evaluation import SOURCES

from ..context.compare import LABELS, REFS, pct, table
from . import ARMS, ROOT

LABELS_07 = {**LABELS, "A": "A 标准 D 配方", "B": "B 模糊", "C": "C 光照", "D": "D 同省分层", "E": "E 联合"}


def save(name, rows):
    path = ROOT / (name + ".csv")
    with path.with_suffix(".tmp").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def render(done):
    runs = {a.upper(): OUTPUT / f"{ROOT.name}-{a}" for a in ARMS if a in done}
    previous = {a: OUTPUT / f"context-06-{a}" for a in ("frozen", "gated")}
    previous = {
        a: p for a, p in previous.items() if all((p / "benchmarks" / f"{k}.csv").is_file() for k in SOURCES)
    }
    summary, provinces, harm, lighting, subsets = [], [], [], [], []
    for key in SOURCES:
        for dest, part in zip(
            (summary, provinces, harm),
            table(key, {**previous, **runs}, compare_against=(*REFS, *(["A"] if "A" in runs else []))),
            strict=True,
        ):
            dest.extend(part)
        for arm, folder in runs.items():
            report = read(folder / "benchmarks" / f"{key}.province.json")
            for period, score in report["time_of_day"].items():
                lighting.append(dict(source=key, arm=arm, period=period, **score))
            for subset, score in report["subsets"].items():
                subsets.append(
                    dict(
                        source=key,
                        arm=arm,
                        subset=subset,
                        plates=score["plates"],
                        exact=score.get("exact", 0),
                        accuracy=score.get("exact", 0) / score["plates"] if score["plates"] else None,
                    )
                )
    for name, rows in (
        ("summary", summary),
        ("provinces", provinces),
        ("harm", harm),
        ("lighting", lighting),
        ("subsets", subsets),
    ):
        save(name, rows)
    lines = [
        "# SpatialAttention 困难场景对照",
        "",
        f"完成 {len(done)} / {len(ARMS)} 组。标注裁图单模型 OCR，含无效样本。仅本轮 A–E 同训练池同选模规则。",
        "三个实拍来源等权。白天目标 99.5%，夜间 98.5%。仅按可信时段真值统计，未知和合成样本不用于验收。",
        "",
        "| 方案 | CCPD2019 | CCPD2020 | CRPD | 实拍等权 | CBLPRD 合成 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a in (*REFS, *previous, *runs):
        acc = {r["source"]: r["accuracy"] for r in summary if r["arm"] == a}
        real = [acc[k] for k in ("ccpd2019", "ccpd2020", "crpd")]
        lines.append(
            "| " + LABELS_07[a] + " | " + " | ".join(map(pct, [*real, mean(real), acc["cblprd"]])) + " |"
        )
    for key in SOURCES:
        lines.extend(
            [
                "",
                f"## {key}",
                "",
                "| 方案 | 整牌 | 首字 | 皖→川 / 皖 | 川→皖 / 川 |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for row in summary:
            if row["source"] == key:
                cross = [f"{row[k + '_cross']}/{row[k]}" if row[k] else "—" for k in ("wan", "chuan")]
                lines.append(
                    "| "
                    + " | ".join(
                        [LABELS_07[row["arm"]], pct(row["accuracy"]), pct(row["prefix_accuracy"]), *cross]
                    )
                    + " |"
                )
    lines.extend(
        ["", "## 分时段结果", "", "| 来源 | 组 | 白天 | 夜间 | 未知条数 |", "|---|---|---:|---:|---:|"]
    )
    for arm in runs:
        for key in SOURCES:
            if key == "cblprd":
                continue
            times = {r["period"]: r for r in lighting if r["source"] == key and r["arm"] == arm}
            values = [pct(times[p]["accuracy"]) if times[p]["plates"] else "无标注" for p in ("day", "night")]
            lines.append(f"| {key} | {arm} | {values[0]} | {values[1]} | {times['unknown']['plates']} |")
    temp = ROOT / "comparison.tmp"
    temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temp.replace(ROOT / "comparison.md")
