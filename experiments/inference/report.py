"""Aggregate completed paired runs without publishing source images or plate numbers."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

from apps.shared.inference.generate_rules import FIELDS

from .ablation import ARMS, SOURCES, records

NAMES = {r[0]: r[2] for r in FIELDS}
NAMES["base"] = "全部优化合计"


def rate(n, total):
    return f"{n}/{total} ({100 * n / total:.2f}%)" if total else "—"


def compare(rows, arm):
    """Treat missed detections as errors and credit no arm for predicting extra characters."""
    pairs = [(r["scores"][arm], r["scores"]["full"]) for r in rows]
    fixed = sum(not before["ok"] and after["ok"] for before, after in pairs)
    hurt = sum(before["ok"] and not after["ok"] for before, after in pairs)
    new_wrong = sum(
        not before["returned"] and after["returned"] > 0 and not after["ok"] for before, after in pairs
    )
    triggered = [i for i, row in enumerate(rows) if (row["used"] if arm == "base" else arm in row["used"])]
    elapsed = [after["ms"] - before["ms"] for before, after in pairs]
    return dict(
        triggered=len(triggered),
        fixed=fixed,
        hurt=hurt,
        new_wrong=new_wrong,
        correct=sum(before["ok"] for before, _ in pairs),
        net_pp=100 * (fixed - hurt) / len(rows),
        off_ms=mean(before["ms"] for before, _ in pairs),
        delta_ms=mean(elapsed),
        triggered_delta_ms=mean(elapsed[i] for i in triggered) if triggered else None,
    )


def overview(rows):
    for arm in ("ocr", "base", "full"):
        scores = [row["scores"][arm] for row in rows]
        ms = [s["ms"] for s in scores]
        yield arm, rate(sum(s["ok"] for s in scores), len(rows)), mean(ms), np.percentile(ms, 95)


def static_report(rows):
    print("## 固定画面连续确认\n")
    print("在引导框内重复同一画面，最多四次，首次确认即停止。仅计累计计算耗时，不计相机帧间等待。\n")
    print("| 策略 | 正确确认 | 错误确认 | 未确认 | 恢复默认后救回 | 恢复默认后误伤 | 平均毫秒 | P95 毫秒 |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    configs = {
        "full": "默认三帧",
        "hdScan": "关闭中心补扫",
        "policeLive": "关闭警牌确认",
        "frames2": "两帧",
        "frames4": "四帧",
    }
    for arm, name in configs.items():
        scores = [row["scores"][arm] for row in rows]
        ms = [s["ms"] for s in scores]
        correct = sum(s["ok"] for s in scores)
        missed = sum(not s["returned"] for s in scores)
        c = compare(rows, arm)
        changed = f"{c['fixed']} | {rate(c['hurt'], correct)}" if arm != "full" else "— | —"
        print(
            f"| {name} | {rate(correct, len(rows))} | {len(rows) - correct - missed} | {missed} | "
            f"{changed} | {mean(ms):.2f} | {np.percentile(ms, 95):.2f} |"
        )
    print(f"\n其中警牌 {sum(r['police'] for r in rows)} 张。静态输入无法评估真实视频的误确认率。")


def report(rows):
    if "frames2" in rows[0]["scores"]:
        static_report(rows)
        return
    # Older runs predate format retry. Report only the paired switches actually measured.
    arms = tuple(arm for arm in ARMS if arm in rows[0]["scores"])
    if any(set(row["scores"]) != set(rows[0]["scores"]) for row in rows):
        raise ValueError("Cannot mix different ablation protocols")
    extra = [r for r in rows if r["extra"]]
    main = [r for r in rows if not r["extra"]]
    print("## 按数据来源统计\n")
    print(
        f"| 来源 | 标注四角单模型 | 关闭 {len(arms)} 项的端到端 | 默认端到端 | 救回 | 误伤 | 默认误读 | 默认无结果 |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    groups = [(source.upper(), [r for r in main if r["source"] == source]) for source in SOURCES]
    if len([group for _, group in groups if group]) > 1:
        groups.append(("主样本合计", main))
    groups.append(("另列特殊牌", extra))
    for name, group in groups:
        if not group:
            continue
        rates = " | ".join(r[1] for r in overview(group))
        missing = sum(not r["scores"]["full"]["returned"] for r in group)
        wrong = len(group) - missing - sum(r["scores"]["full"]["ok"] for r in group)
        change = compare(group, "base")
        print(f"| {name} | {rates} | {change['fixed']} | {change['hurt']} | {wrong} | {missing} |")
    print("\n## 主样本逐项关闭对照\n")
    print(
        "| 规则 | 触发图数 | 关闭后正确 | 救回 | 误伤率 | 新增错误读数 | 净增百分点 | 关闭后均时 | 全样本耗时差 | 触发时耗时差 |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in (*arms, "base"):
        c = compare(main, arm)
        delta = c["triggered_delta_ms"]
        triggered_cost = "—" if delta is None else f"{delta:+.2f}"
        harmed = rate(c["hurt"], c["correct"]) if c["triggered"] else "—"
        print(
            f"| {NAMES[arm]} | {c['triggered']} | {c['correct']} | {c['fixed']} | {harmed} | "
            f"{c['new_wrong']} | {c['net_pp']:+.2f} | {c['off_ms']:.2f} | {c['delta_ms']:+.2f} | {triggered_cost} |"
        )
    print("\n## 主样本推理耗时（毫秒/张）\n")
    print("| 流程 | 平均 | P95 |\n| --- | ---: | ---: |")
    for label, (_, _, avg, p95) in zip(
        ("单模型", f"端到端关闭 {len(arms)} 项", "端到端默认"), overview(main), strict=True
    ):
        print(f"| {label} | {avg:.2f} | {p95:.2f} |")
    print("\n## 特殊牌覆盖\n")
    for label, group in (("主样本", main), ("另列样本", extra)):
        if not group:
            continue
        print(
            f"- {label}中警牌 {sum(r['police'] for r in group)} 张，第二位 O 共 "
            f"{sum(r['region_o'] for r in group)} 张，标为双行的有 {sum(r['double'] for r in group)} 张。"
        )
    if extra:
        for arm in (*arms, "base"):
            c = compare(extra, arm)
            if c["triggered"]:
                print(
                    f"- 另列样本的{NAMES[arm]}触发 {c['triggered']} 张，救回 {c['fixed']} 张，"
                    f"误伤 {c['hurt']} 张。触发时平均耗时差 {c['triggered_delta_ms']:+.2f} 毫秒。"
                )


def checked_rows(folder):
    protocol = json.loads((folder / "protocol.json").read_text())
    rows = list(records(folder / "scores.jsonl"))
    ids = [row["sha256"] for row in rows]
    digest = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    if not ids or len(ids) != len(set(ids)) or digest != protocol["set_sha256"]:
        raise ValueError("Incomplete, duplicated or reordered paired results")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    report(checked_rows(parser.parse_args().folder))
