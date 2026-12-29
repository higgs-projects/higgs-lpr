"""Compare complete, pinned ONNX evaluations without combining overlapping test sets."""

import os

import cv2

from training import MODELS, file_sha256
from training.artifacts import read, write_json
from training.benchmark import benchmark
from training.data.paths import settings
from training.evaluation import required

from .. import study_input
from .ablation import ARMS

SOURCES = ("ccpd2019", "ccpd2020", "crpd", "clpd", "cblprd", "internal")


def observation(run, source, reference=False):
    if source == "internal":
        result = read(run / "test.json")
        protocol = result["rectification"]
        identity = (result["test"], protocol["mode"], protocol["scene_manifests"])
        if reference:
            if result["limited"]:
                raise ValueError("Limited internal reference")
            total = result["total"]
            digest = result["recognition_sha256"]
        else:
            c = result["counts"]
            total = dict(c, plates=c["rectified"], exact=c["recognition_exact"])
            digest = result["artifacts"][f"recog_{result['recognizer']}.onnx"]
        if total["plates"] != result["test"]["recognition"]["plates"]:
            raise ValueError("Partial internal evaluation")
    else:
        folder = run if reference else run / "benchmarks"
        result = read(folder / f"{source}.province.json")
        if result["limited"] or result["source"] != source or result["task"] != "annotated_crop_ocr":
            raise ValueError(f"Unexpected protocol for {source}")
        identity = tuple(result[k] for k in ("split", "index_sha256", "geometry", "ptn_sha256"))
        total = result["total"]
        digest = result["recognition_sha256"]
    path = (
        MODELS / "reference/SunlifeV" if reference else run / "models"
    ) / f"recog_{result['recognizer']}.onnx"
    if file_sha256(path) != digest:
        raise ValueError(f"Stale model in {run.name}")
    return (identity, total["plates"]), total


def replay(root, reference, svtr):
    """Fill in sequence breakdowns missing from historical benchmark files, without rewriting them."""
    cv2.setNumThreads(1)
    previous = study_input(root.parent, read(root / "run.json")["study"]["previous"])
    models = {
        "ClearLPR": (reference, MODELS),
        "上一轮": (previous, previous / "models"),
        "SVTR-T": (svtr, svtr / "models"),
    }
    for key in ("ccpd2020", "clpd", "crpd", "cblprd", "ccpd2019"):
        for name, (run, folder) in models.items():
            dest = root / "replay" / name / f"{key}.json"
            if dest.exists():
                continue
            original = read((run if run == reference else run / "benchmarks") / f"{key}.province.json")
            result = benchmark(
                settings().root, key, folder, recognizer=original["recognizer"], by_province=True, workers=2
            )
            fields = ("index_sha256", "split", "recognition_sha256", "geometry", "ptn_sha256")
            if any(original[k] != result[k] for k in fields) or any(
                result["total"].get(k) != v for k, v in original["total"].items()
            ):
                raise ValueError(f"Unmatched historical replay: {name}/{key}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            write_json(dest, result)
            print(name, key, result["total"], flush=True)
            render(root, reference, svtr)


def effects(results):
    """Fixed 2x2 comparisons on a common head architecture; never pick an arm by test score."""
    arms = ("heads", "length", "repeat", "both")
    rows = []
    for key in SOURCES:
        if not all(key in results.get(arm, {}) for arm in arms):
            continue
        base, length, repeat, both = (results[arm][key] for arm in arms)
        error_change = (
            both.get("too_short", 0)
            + both.get("too_long", 0)
            - base.get("too_short", 0)
            - base.get("too_long", 0)
        )
        repeat_gain = both.get("repeat_exact", 0) - base.get("repeat_exact", 0)
        n = base["plates"]
        length_gain, copy_gain, joint = (
            100 * (t["exact"] - base["exact"]) / n for t in (length, repeat, both)
        )
        rows.append(
            f"| {key} | {length_gain:+.3f} | {copy_gain:+.3f} | {joint:+.3f} | {joint - length_gain - copy_gain:+.3f} | "
            f"{error_change:+d} | {repeat_gain:+d} |"
        )
    return rows


def render(root, reference, svtr):
    previous = study_input(root.parent, read(root / "run.json")["study"]["previous"])
    runs = {"ClearLPR": reference, "上一轮": previous, "SVTR-T": svtr}
    runs.update({arm: root.with_name(f"{root.name}-{arm}") for arm in ARMS})
    lines = [
        "# SpatialAttention 消融对比",
        "",
        "按标注角点或原始车牌裁图计算整牌完全匹配率。各数据集独立统计，内部留出和公开集有重叠。"
        "CBLPRD 使用合成验证集，其他公开来源使用官方测试划分。未完成的单元格显示为 —。",
        "",
        "| 模型 | " + " | ".join(SOURCES) + " |",
        "| --- |" + " ---: |" * len(SOURCES),
    ]
    baseline = {}
    scores = {}
    details = []
    breakdown = []
    results = {}
    for name, run in runs.items():
        row = [name]
        scores[name] = {}
        results[name] = {}
        for key in SOURCES:
            try:
                identity, counts = observation(run, key, reference=name == "ClearLPR")
            except FileNotFoundError:
                if (
                    name in ARMS
                    and not (
                        run / ("test.json" if key == "internal" else f"benchmarks/{key}.province.json")
                    ).exists()
                ):
                    row.append("—")
                    continue
                raise
            if identity != baseline.setdefault(key, identity):
                raise ValueError(f"Protocol or denominator mismatch: {name} {key}")
            n, correct = counts["plates"], counts["exact"]
            rate = 100 * correct / n
            scores[name][key] = rate
            row.append(f"{rate:.3f}%")
            replay_path = root / "replay" / name / f"{key}.json"
            if replay_path.is_file():
                replayed = read(replay_path)
                if replayed["total"]["exact"] != correct or replayed["total"]["plates"] != n:
                    raise ValueError("Replayed score changed")
                counts = replayed["total"]
            results[name][key] = counts
            if "length_7" in counts or "length_8" in counts:

                def fraction(numerator, denominator):
                    if not counts.get(denominator):
                        return "—"
                    return f"{counts.get(numerator, 0)}/{counts[denominator]}"

                breakdown.append(
                    f"| {name} | {key} | {fraction('exact_7', 'length_7')} | "
                    f"{fraction('exact_8', 'length_8')} | {fraction('repeat_exact', 'repeat')} | "
                    f"{fraction('no_repeat_exact', 'no_repeat')} | "
                    f"{counts.get('too_short', 0)}/{counts.get('too_long', 0)} | "
                    f"{counts.get('lost_repeat', 0)}/{counts.get('added_repeat', 0)} |"
                )
            if name in ARMS:
                gap = max(0, required(n) - correct)
                wrong = counts.get("too_short", 0) + counts.get("too_long", 0)
                details.append(
                    f"| {name} | {key} | {correct}/{n} | {rate - scores['ClearLPR'][key]:+.3f} | "
                    f"{rate - scores['上一轮'][key]:+.3f} | {gap} | {wrong} | "
                    f"{counts.get('7_to_8', 0)}/{counts.get('8_to_7', 0)}/{counts.get('other_length', 0)} | "
                    f"{counts.get('repeat_exact', 0)}/{counts.get('repeat', 0)} | "
                    f"{counts.get('lost_repeat', 0)}/{counts.get('added_repeat', 0)} |"
                )
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "color 只训练颜色。context 只更新读号上下文，heads 同时更新共享分类器。"
        "length、repeat、both 在 heads 上分别添加长度、相邻重复或两种监督。"
        "所有新组使用同一份颜色权重，不使用蒸馏。",
        "",
        "各组仅按原验证集选轮次。差值单位为百分点。长度与重复仅分析可评测且字符表可表示的车牌。"
        "纯漏重和纯增重指只删去一个相邻重复字符即可完全匹配的情况。",
        "",
        "| 组 | 来源 | 整牌正确 | 比原版 | 比上一轮 | 距 99.5% 还需读对 | 长度错 | 7→8/8→7/其他 | 重复牌正确 | 纯漏重/纯增重 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *details,
        "",
        "## 固定上下文与分类器的四组对照",
        "",
        "以下均相对 heads。整牌全对率变化和交互项以百分点计。交互项等于联合变化减去两个单项变化之和。"
        "末两列为 both 相对 heads 的块数变化。四组数据齐全后才计算，单次种子结果不能推断统计显著性。",
        "",
        "| 来源 | 仅长度 | 仅重复 | 联合 | 交互项 | 长度错误变化 | 重复牌读对数变化 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *effects(results),
        "",
        "## 字符长度与连续重复分组",
        "",
        "历史模型用原权重重新统计，整牌正确数与原始报告一致后才纳入。下表均为正确数/样本数，最后两列为错误数。",
        "",
        "| 模型 | 来源 | 七位 | 八位 | 有连续重复 | 无连续重复 | 短/长 | 漏重复/多重复 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *breakdown,
    ]
    temp = root / f"comparison.{os.getpid()}.tmp"
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(root / "comparison.md")
