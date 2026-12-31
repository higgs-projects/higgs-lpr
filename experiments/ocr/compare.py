"""Compare completed partitions against the matched training controls."""

import csv
import json


def control_changes(data, part, output, control):
    """Compare to a matched fine-tune as well as to the published model."""
    arm = data["arm"]
    path = output / f"{data['model']}-{control}/scores/{part}.json"
    baseline = {}
    if control and path.exists():
        ref = json.loads(path.read_bytes())
        if (
            any(ref.get(k) != data.get(k) for k in ("model", "index", "split", "periods"))
            or ref["weights"][0] != data["weights"][0]
        ):
            raise ValueError(f"Unmatched inputs for {part} and arm {arm}")
        baseline = {tuple(r[:2]): r for r in ref["metrics"]}
    for row in data["metrics"]:
        other = baseline.get(tuple(row[:2]))
        if other is None:
            yield [*row, "", "", ""]
            continue
        if row[2:4] != other[2:4] or row[10] != other[10]:
            raise ValueError("Unmatched denominators")
        yield [*row, control, round(row[6] - other[6], 5), round(row[12] - other[12], 5) if row[10] else ""]


def report(output, arms):
    for kind, fields in (
        (
            "metrics",
            [
                "维度",
                "组别",
                "样本",
                "不可评",
                "原版同裁图%",
                "原版整牌%",
                "实验整牌%",
                "变化百分点",
                "纠正",
                "误伤",
                "有省份标注的牌数",
                "原版首字%",
                "实验首字%",
                "已标色数",
                "原版颜色分类%",
                "实验颜色分类%",
                "微调对照组",
                "较对照整牌变化百分点",
                "较对照首字变化百分点",
            ],
        ),
        ("confusion", ["场景", "权重", "真实首字", "预测首字", "数量"]),
    ):
        path = output / f"{kind}.csv"
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["模型", "实验", "数据集", *fields])
            for src in sorted(output.glob("*-?/scores/*.json")):
                data = json.loads(src.read_bytes())
                data["arm"] = src.parent.parent.name.rsplit("-", 1)[1]
                rows = (
                    control_changes(data, src.stem, output, arms[data["arm"]].get("control"))
                    if kind == "metrics"
                    else data[kind]
                )
                for row in rows:
                    writer.writerow([data["model"], data["arm"], src.stem, *row])
        tmp.replace(path)
