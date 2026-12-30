"""Join sealed reads to predictions, without exposing individual answers in the review loop."""

import csv
import fcntl
import json
import shutil
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

from training import MODELS, OUTPUT, file_sha256
from training.artifacts import read, verify
from training.bundle import recognition_path
from training.data.quality import unreadable
from training.inference import RecognitionModel, rectify

from .blind import OUT, SOURCES_REAL, load

HISTORY = OUT / "history"
ARMS = ("frozen", "slow", "isolated", "gated")
LIVE = ("cnn_ctc_ref", "cnn_ctc", "spatial_attention", "svtr", "translprnet")
NAMES = {
    "original": "ClearLPR 原版",
    "tuned": "SpatialAttention D",
    "context": "D 换回上下文",
    "frozen": "冻结上下文",
    "slow": "上下文低学习率",
    "isolated": "首字独立",
    "gated": "首字门控",
    "cnn_ctc_ref": "CNN+CTC 原版",
    "cnn_ctc": "CNN+CTC 移动版",
    "spatial_attention": "SpatialAttention 移动版",
    "svtr": "SVTR-T 预览第 3 轮",
    "translprnet": "TransLPRNet 预览第 1 轮",
}


def history(db):
    """Import once. Verify source, line, plate, truth and prediction digests."""
    if db.execute("SELECT count(*) FROM sqlite_master WHERE name='history'").fetchone()[0]:
        return
    base = HISTORY / "ocr-05/module-swap"
    with (base / "protocol.csv").open(encoding="utf-8-sig") as fp:
        refs = {r["source"]: r for r in csv.DictReader(fp)}
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE history(source TEXT,line INTEGER,plate INTEGER,outputs TEXT NOT NULL, PRIMARY KEY(source,line,plate))"
        )
        for key in SOURCES_REAL:
            spec = json.loads(db.execute("SELECT spec FROM protocols WHERE source=?", (key,)).fetchone()[0])
            if (
                refs[key]["index_sha256"] != spec["index_sha256"]
                or refs[key]["split"] != spec["origin_split"]
            ):
                raise ValueError("Wrong historical protocol")
            with ExitStack() as files:

                def stream(file, digest):
                    verify(file, digest)
                    return csv.DictReader(files.enter_context(file.open(encoding="utf-8-sig")))

                original = sorted(
                    stream(base / f"{key}.csv", refs[key]["predictions_sha256"]),
                    key=lambda row: (int(row["line"]), int(row["plate_index"])),
                )
                runs = []
                for arm in ARMS:
                    folder = (OUTPUT if arm == "frozen" else HISTORY) / ("context-06-" + arm) / "benchmarks"
                    meta = read(folder / f"{key}.province.json")
                    if (
                        meta["index_sha256"] != spec["index_sha256"]
                        or meta["evaluation"]["layout"] != "raw"
                        or meta["limited"]
                    ):
                        raise ValueError("Changed benchmark")
                    runs.append(stream(folder / f"{key}.csv", meta["prediction_sha256"]))
                samples = db.execute(
                    """SELECT line,plate,sha,truth,valid FROM samples s JOIN views v ON v.id=s.view_id
                                      WHERE s.source=? ORDER BY line,plate""",
                    (key,),
                )
                records = []
                for sample, ref, *parts in zip(samples, original, *runs, strict=True):
                    line, j, sha, truth, valid = sample
                    if any((int(r["line"]), int(r["plate_index"])) != (line, j) for r in (ref, *parts)):
                        raise ValueError(f"Order mismatch {key} {line}")
                    if (ref["sha256"], ref["truth"], int(ref["valid"])) != (sha, truth, valid):
                        raise ValueError(f"Different annotation {key} {line}")
                    predictions = {a: ref[a] for a in ("original", "tuned", "context")}
                    predictions.update((arm, r["prediction"]) for arm, r in zip(ARMS, parts, strict=True))
                    records.append((key, line, j, json.dumps(predictions, ensure_ascii=False)))
                if len(records) != spec["plates"]:
                    raise ValueError("Incomplete predictions")
                db.executemany("INSERT INTO history VALUES(?,?,?,?)", records)


def frozen_models(db):
    """Keep the same five local exports even when the app publishes new weights."""
    folder = OUT / "models"
    versions = dict(db.execute("SELECT * FROM versions"))
    if not folder.exists():
        with TemporaryDirectory(dir=OUT) as tmp:
            stage = Path(tmp) / "models"
            for name in LIVE:
                root = MODELS / "experimental" / name if name in ("svtr", "translprnet") else MODELS
                _, path = recognition_path(root, name)
                dest = stage / name
                dest.mkdir(parents=True)
                shutil.copyfile(path, dest / path.name)
                shutil.copyfile(path.with_name("interface.json"), dest / "interface.json")
                if versions:
                    verify(dest / path.name, versions[name])
            stage.rename(folder)
    models = {name: RecognitionModel(folder / name, recognizer=name, threads=1) for name in LIVE}
    digests = {name: file_sha256(m.path) for name, m in models.items()}
    if versions and versions != digests:
        raise ValueError("Model export changed during review")
    if not versions:
        with db:
            db.executemany("INSERT INTO versions VALUES(?,?)", digests.items())
    return models


def infer(db):
    todo = db.execute("""SELECT v.* FROM views v JOIN reads r ON r.view_id=v.id
                       LEFT JOIN predictions p ON p.view_id=v.id WHERE p.view_id IS NULL ORDER BY v.id""").fetchall()
    if not todo:
        return
    models = frozen_models(db)
    for batch in batched(todo, 60):
        outputs = []
        for item in batch:
            result = {name: "" for name in LIVE}
            if item["valid"]:
                im, q = load(item)
                if im is None:
                    raise ValueError("Source decode failed")
                for name, m in models.items():
                    result[name] = m.read(rectify(im, q, m.size))[0]
            outputs.append((item["id"], json.dumps(result, ensure_ascii=False)))
        with db:
            db.executemany("INSERT INTO predictions VALUES(?,?)", outputs)


def measures(db):
    # The official view expands duplicate records. The unique view takes the first occurrence.
    counts = defaultdict(Counter)
    seen = set()
    query = """SELECT s.source,s.truth,s.view_id,r.grade,v.valid,r.reading,h.outputs,p.result
             FROM samples s JOIN reads r USING(view_id) JOIN views v ON v.id=s.view_id
             JOIN history h USING(source,line,plate) JOIN predictions p ON p.view_id=s.view_id
             ORDER BY s.source,s.line,s.plate"""
    for source, truth, view, grade, valid, reading, archived, local in db.execute(query):
        preds = json.loads(archived) | json.loads(local)
        if set(preds) != NAMES.keys():
            raise ValueError("Missing model")
        hits = [name for name, pred in preds.items() if valid and pred == truth]
        for mode in ("official",) if view in seen else ("official", "unique"):
            for key in (source, "all"):
                for group in (grade, "all"):
                    row = counts[mode, key, group]
                    row["n"] += 1
                    row["invalid"] += int(not valid)
                    row["read_exact"] += int(reading == truth)
                    row.update(hits)
                    if unreadable(reading):
                        row["blank"] += 1
                        row["blank_any"] += bool(hits)
                        row.update("blank_" + name for name in hits)
        seen.add(view)
    return counts


def pct(n, d):
    return f"{n / d:.2%}" if d else "—"


def export_grades(db):
    # Public row coordinates enable joins without publishing numbers from any answer key.
    cursor = db.execute("""SELECT s.source,s.line,s.plate AS plate_index,s.subset,r.view_id,r.grade,
                            r.reading AS blind_read,v.valid AS valid_corners,
                            r.reviewed AS reviewed_utc,r.sheet AS sheet_sha256 FROM reads r JOIN samples s USING(view_id)
                            JOIN views v ON v.id=r.view_id ORDER BY r.view_id,s.line,s.plate""")
    with ExitStack() as files:
        writers = {}
        for name in ("grades", "filtered", "excluded"):
            file = files.enter_context((OUT / f"{name}.tmp").open("w", encoding="utf-8-sig", newline=""))
            writers[name] = csv.writer(file)
            writers[name].writerow([column[0] for column in cursor.description])
        for row in cursor:
            writers["grades"].writerow(row)
            writers["excluded" if unreadable(row[6]) else "filtered"].writerow(row)
    for name in writers:
        (OUT / f"{name}.tmp").replace(OUT / f"{name}.csv")


def report(db):
    counts = measures(db)
    total, completed, scored = [
        db.execute("SELECT count(*) FROM " + t).fetchone()[0] for t in ("views", "reads", "predictions")
    ]
    if completed != scored or counts["unique", "all", "all"]["n"] != completed:
        raise ValueError("Reads and predictions disagree, rerun report")
    complete = completed == total
    denominators = dict(db.execute("SELECT source,count(*) FROM samples GROUP BY source"))
    denominators["all"] = sum(denominators.values())
    if complete and any(counts["official", key, "all"]["n"] != n for key, n in denominators.items()):
        raise ValueError("Official counts differ from the original protocol")
    export_grades(db)
    headline = "全量" if complete else "阶段性"
    lines = [
        f"# 四库盲读 · {headline}对比",
        "",
        f"已盲读 {completed:,} / {total:,} 个独立裁图，覆盖 {counts['official', 'all', 'all']['n']:,} / {denominators['all']:,} 条原始记录。",
        "按四角裁图比较单模型整牌全对率。主表保留重复项，越界等无效框按错计。空档用 — 表示。",
        "A 整牌较有把握，B 有局部疑问，C 严重退化，D 遮挡、截断或框可疑。等级来自 GPT 盲读，与读号是否正确分开记录。",
        "公开数据没有可靠昼夜时段，不能据此验收白天和夜间目标。",
        "",
    ]
    if not complete:
        lines.extend(["阶段结果仅代表已读部分。采用来源轮换，先耗尽小库，不可据此估计全库表现。", ""])
    lines.extend(
        [
            "[逐牌盲读](grades.csv) · [含去重口径的模型指标](metrics.csv)",
            "",
            "## 盲读覆盖与整牌一致率（去重）",
            "",
            "| 来源 | 已读 / 全部 | A | B | C | D | GPT 盲读与官方整牌一致 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    unique = dict(db.execute("SELECT source,count(*) FROM views GROUP BY source"))
    unique["all"] = total
    for key in (*SOURCES_REAL, "all"):
        whole = counts["unique", key, "all"]
        grades = [str(counts["unique", key, g]["n"]) for g in "ABCD"]
        lines.append(
            "| "
            + " | ".join(
                [key, f"{whole['n']} / {unique[key]}", *grades, pct(whole["read_exact"], whole["n"])]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "问号和缺字都按整牌不一致计。盲读一致率只反映此次转录与官方标注的吻合程度，不能当作人眼识别上限。",
            "",
        ]
    )
    total_row = counts["unique", "all", "all"]
    lines.extend(
        [
            "## 排除 GPT 完全未读出字符的样本（辅助分析）",
            "",
            f"去重后有 {total_row['blank']:,} 张只写了问号，其中 {total_row['blank_any']:,} 张至少有一个模型整牌匹配原标注。",
            "只按盲读是否含有可辨字符筛选。部分读出、读错和有疑问的样本都保留。该口径不能用于替代原始评测。",
            "",
            "[保留清单](filtered.csv) · [排除明细](excluded.csv)",
            "",
            "| 来源 | 已读原始记录 | 排除 | 保留 | 覆盖率 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for key in (*SOURCES_REAL, "all"):
        row = counts["official", key, "all"]
        kept = row["n"] - row["blank"]
        lines.append(f"| {key} | {row['n']} | {row['blank']} | {kept} | {pct(kept, row['n'])} |")
    lines.extend(["", "| 模型 | 全部已读 | 筛选后 | 被排除部分 |", "|---|---:|---:|---:|"])
    for name, label in NAMES.items():
        row = counts["official", "all", "all"]
        removed = row["blank_" + name]
        score = pct(row[name] - removed, row["n"] - row["blank"])
        lines.append(f"| {label} | {pct(row[name], row['n'])} | {score} | {pct(removed, row['blank'])} |")
    lines.append("")
    records = []
    for key in (*SOURCES_REAL, "all"):
        groups = ["A", "B", "C", "D", "all"]
        rows = [counts["official", key, g] for g in groups]
        lines.extend(
            [
                f"## {key}　{rows[-1]['n']:,} / {denominators[key]:,}",
                "",
                "| 模型 | A | B | C | D | 全部已读 |",
                "|---|---:|---:|---:|---:|---:|",
                "| 样本数 | " + " | ".join(str(c["n"]) for c in rows) + " |",
            ]
        )
        for name, label in NAMES.items():
            lines.append("| " + label + " | " + " | ".join(pct(c[name], c["n"]) for c in rows) + " |")
            for mode in ("official", "unique"):
                for g in groups:
                    c = counts[mode, key, g]
                    n = c["n"]
                    records.append(
                        dict(
                            mode=mode,
                            source=key,
                            grade=g,
                            model=name,
                            plates=n,
                            invalid=c["invalid"],
                            exact=c[name],
                            accuracy=c[name] / n if n else None,
                            blind_read_exact=c["read_exact"],
                        )
                    )
        lines.append("")
    with (OUT / "metrics.tmp").open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(records[0]))
        out.writeheader()
        out.writerows(records)
    (OUT / "metrics.tmp").replace(OUT / "metrics.csv")
    (OUT / "comparison.tmp").write_text("\n".join(lines))
    (OUT / "comparison.tmp").replace(OUT / "comparison.md")
    print("reviewed", completed, "of", total, "scored", scored, "complete", complete)


def publish(db):
    with (OUT / "report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        history(db)
        infer(db)
        report(db)
