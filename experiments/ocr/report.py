"""Per-source results. No aggregate across overlapping internal and public evaluations."""

from training import PROVINCES
from training.artifacts import read, write_json
from training.evaluation import required

from . import ARMS, NETWORKS, SOURCES, TITLES
from .evaluation import destination
from .scoring import COLUMNS
from .spatial_attention.province.report import percent, write_csv

HISTORY = {
    "cnn_ctc": ["A", "mixed-01"],
    "svtr": ["A"],
    "spatial_attention": ["A", "mixed-01", "04-prefix", "04-confusion", "04-jitter", "04-combined"],
}


def summarize(row):
    total = row["total"]
    n, exact = total["plates"], total["exact"]
    if not n or row["limited"] or row["task"] != "annotated_crop_ocr":
        raise ValueError("Only complete evaluations are comparable")
    return dict(
        plates=n,
        exact=exact,
        accuracy=exact / n,
        need_995=max(0, required(n) - exact),
        prefix_accuracy=row["province_accuracy"],
        prefix_macro_accuracy=row["prefix_macro_accuracy"],
        province_plates=row["province_plates"],
        model_sha256=row["recognition_sha256"],
    )


def breakdown(row, summary, identity, provinces):
    matrix = row["confusion"]
    if matrix["columns"] != COLUMNS or sum(map(sum, matrix["rows"].values())) != summary["province_plates"]:
        raise ValueError("Inconsistent matrix totals")
    rows = [["真实省份 / 预测首字", *COLUMNS]]
    for i, p in enumerate(PROVINCES):
        values = matrix["rows"][p]
        stats = row["provinces"].get(p, {})
        if (
            len(values) != len(COLUMNS)
            or sum(values) != stats.get("plates", 0)
            or values[i] != stats.get("prefix_correct", 0)
        ):
            raise ValueError(f"Inconsistent counts: {identity} {p}")
        rows.append([p, *values])
        provinces.append(
            [
                *identity,
                p,
                sum(values),
                values[i],
                stats.get("prefix_accuracy"),
                stats.get("exact", 0),
                stats.get("plate_accuracy"),
                values[COLUMNS.index("皖")] if p != "皖" else "",
            ]
        )
    return rows


def render(root):
    lines = [
        "# 三种车牌识别网络的数据消融",
        "",
        "A 为各自固定基线。CNN+CTC 与 SpatialAttention 分别使用原版 CNN+CTC、ClearLPR。SVTR-T 以 svtr-mixed-01-r2 的最佳权重作为 A 和上一轮。",
        "B 降低省份上限，C 在 B 上平衡来源与成像条件，D 增加同号变形，E 补强特殊牌，F 合并 C、D、E。04 各行是 SpatialAttention 上一轮全部结果。",
        "使用标注裁图，单模型整牌完全匹配。各来源可能重叠，CBLPRD 为合成验证集。差值单位为百分点，缺口表示达到 99.5% 还需要多读对的块数。尚未完成的行留空。",
        "",
        "[各省首字结果](provinces.csv) · [混淆矩阵](matrices) · [详细计数与各组差值](comparison.json)",
        "",
    ]
    provinces = [
        ["来源", "网络", "组", "省份", "样本", "首字正确", "首字准确率", "整牌正确", "整牌准确率", "误读为皖"]
    ]
    result = {}
    for source in SOURCES:
        result[source] = {}
        lines.extend(
            [
                f"## {source}",
                "",
                "| 网络 | 组 | 整牌正确 | 整牌准确率 | 首字准确率 | 首字宏平均 | 较 A | 较 mixed-01 | 缺口 |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        identity = None
        for net in NETWORKS:
            rows = result[source][net] = {}
            for name in (*HISTORY[net], *ARMS):
                path = destination(root, net, name, source)
                if not path.exists():
                    lines.append(f"| {TITLES[net]} | {name} | — | — | — | — | — | — | — |")
                    continue
                row = read(path)
                item = rows[name] = summarize(row)
                key = (item["plates"], {k: v["plates"] for k, v in row["provinces"].items()})
                if identity is not None and key != identity:
                    raise ValueError(f"Unmatched denominator: {source}/{net}/{name}")
                identity = key
                item["changes_pp"] = {}
                for reference, base in rows.items():
                    item["changes_pp"][reference] = {
                        k: 100 * (item[k] - base[k])
                        for k in ("accuracy", "prefix_accuracy", "prefix_macro_accuracy")
                        if item[k] is not None and base[k] is not None
                    }
                ref = "A" if net == "svtr" else "mixed-01"
                deltas = [
                    f"{item['changes_pp'][k]['accuracy']:+.3f}" if k in rows else "—" for k in ("A", ref)
                ]
                rel = f"matrices/{source}/{net}/{name}.csv"
                matrix = breakdown(row, item, (source, net, name), provinces)
                if not (root / rel).exists():
                    write_csv(root / rel, matrix)
                lines.append(
                    f"| {TITLES[net]} | [{name}]({rel}) | {item['exact']}/{item['plates']} | {percent(item['accuracy'])} | "
                    f"{percent(item['prefix_accuracy'])} | {percent(item['prefix_macro_accuracy'])} | {deltas[0]} | {deltas[1]} | {item['need_995']} |"
                )
        lines.append("")
    write_json(root / "comparison.json", result)
    write_csv(root / "provinces.csv", provinces)
    tmp = root / "comparison.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(root / "comparison.md")
    return result
