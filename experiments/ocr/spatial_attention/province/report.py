"""Report complete sources as they finish. Never aggregate overlapping test sets."""

import csv
from pathlib import Path

from training import PROVINCES
from training.artifacts import read, write_json
from training.evaluation import required

from ...scoring import COLUMNS
from ..report import SOURCES
from ..vision.train import ARMS as PREVIOUS
from .train import ARMS

BASELINES = ("ClearLPR", *PREVIOUS)


def result_path(root, name, source):
    if name in BASELINES:
        return root / "baselines" / name / f"{source}.json"
    run = root.with_name(f"{root.name}-{name}")
    return run / ("test.json" if source == "internal" else f"benchmarks/{source}.province.json")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(rows)
    temp.replace(path)


def percent(value):
    return "—" if value is None else f"{100 * value:.3f}%"


def render(root: Path, control):
    lines = [
        "# SpatialAttention 省份首字消融",
        "",
        f"对照组为上一轮 {control}。按上一轮验证分选定解冻范围。只统计标注裁图上的单模型结果。",
        "各测试来源有重叠，分别报告。CBLPRD 为合成验证集。破折号表示尚未评测或无样本。",
        "差值为整牌准确率百分点。距目标为达到 99.5% 还需读对的车牌数。",
        "",
        "[各省首字和整牌统计](provinces.csv) · [首字混淆矩阵](matrices) · [汇总](comparison.json)",
        "",
    ]
    table = [["数据集", "模型", "省份", "样本数", "首字正确数", "首字准确率", "整牌正确数", "整牌准确率"]]
    summary = {}
    for source in SOURCES:
        rows = summary[source] = {}
        lines += [
            f"## {source}",
            "",
            "| 模型 | 整牌正确数 | 整牌准确率 | 首字准确率 | 各省首字宏平均 | 较 ClearLPR | 较对照组 | 距目标 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        reports = {
            name: read(path)
            for name in (*BASELINES, *ARMS)
            if (path := result_path(root, name, source)).exists()
        }
        for name in (*BASELINES, *ARMS):
            if name not in reports:
                lines.append(f"| {name} | — | — | — | — | — | — | — |")
                continue
            result = reports[name]
            counts = result["total"]
            n, exact = counts["plates"], counts["exact"]
            if (
                result["limited"]
                or "ClearLPR" not in reports
                or n != reports["ClearLPR"]["total"]["plates"]
                or result["province_plates"] != reports["ClearLPR"]["province_plates"]
            ):
                raise ValueError("Limited or unmatched run")
            acc = exact / n
            row = rows[name] = dict(
                plates=n,
                exact=exact,
                accuracy=acc,
                need_995=max(0, required(n) - exact),
                prefix_accuracy=result["province_accuracy"],
                prefix_macro_accuracy=result["prefix_macro_accuracy"],
                province_plates=result["province_plates"],
            )
            deltas = []
            for base in ("ClearLPR", control):
                if base not in reports:
                    deltas.append("—")
                    continue
                baseline = reports[base]
                delta = 100 * (exact - baseline["total"]["exact"]) / n
                for field, key in (
                    ("prefix", "province_accuracy"),
                    ("prefix_macro", "prefix_macro_accuracy"),
                ):
                    if result[key] is not None and baseline[key] is not None:
                        row[f"{field}_vs_{base}_pp"] = 100 * (result[key] - baseline[key])
                row[f"vs_{base}_pp"] = delta
                deltas.append(f"{delta:+.3f}")
            matrix = result["confusion"]
            rel = f"matrices/{source}/{name}.csv"
            matrix_rows = [["真实省份 / 预测首字", *matrix["columns"]]]
            if sum(map(sum, matrix["rows"].values())) != result["province_plates"]:
                raise ValueError(f"Incomplete confusion matrix {name} {source}")
            for province in PROVINCES:
                stats = result["provinces"].get(province, {})
                values = matrix["rows"][province]
                if (
                    sum(values) != stats.get("plates", 0)
                    or matrix["columns"] != COLUMNS
                    or values[COLUMNS.index(province)] != stats.get("prefix_correct", 0)
                ):
                    raise ValueError(f"Malformed confusion matrix {name} {source}")
                matrix_rows.append([province, *values])
                table.append(
                    [
                        source,
                        name,
                        province,
                        sum(values),
                        stats.get("prefix_correct", 0),
                        stats.get("prefix_accuracy"),
                        stats.get("exact", 0),
                        stats.get("plate_accuracy"),
                    ]
                )
            write_csv(root / rel, matrix_rows)
            lines.append(
                f"| [{name}]({rel}) | {exact}/{n} | {percent(acc)} | {percent(row['prefix_accuracy'])} | "
                f"{percent(row['prefix_macro_accuracy'])} | {deltas[0]} | {deltas[1]} | {row['need_995']} |"
            )
        lines.append("")
    write_csv(root / "provinces.csv", table)
    write_json(root / "comparison.json", summary)
    temp = root / "comparison.tmp"
    temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temp.replace(root / "comparison.md")
    return summary
