"""Full-video, event-level evaluation of the shared phone scanner on a single CPU worker."""

import argparse
import hashlib
import json
import struct
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import cv2

OUTCOMES = ("漏采", "采样帧无可标注牌框", "漏定位", "字符读错", "读对但未确认", "错误确认", "正确确认")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def frames(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频 {path}")
    try:
        previous = -1
        index = 0
        while True:
            ok, image = cap.read()
            if not ok:
                break
            ms = round(cap.get(cv2.CAP_PROP_POS_MSEC))
            if ms <= previous:
                raise ValueError(f"视频缺少递增的帧时间戳，第 {index} 帧")
            yield index, ms, image
            index += 1
            previous = ms
        expected = round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not index or (expected > 0 and index != expected):
            raise ValueError(f"视频未完整解码，读到 {index} 帧，容器报告 {expected} 帧")
    finally:
        cap.release()


def initialize(args):
    if args.labels.exists():
        raise FileExistsError(args.labels)
    for index, ms, image in frames(args.video):
        pass
    h, w = image.shape[:2]
    save(
        args.labels,
        dict(
            schema="traffic-events/v1",
            video_sha256=digest(args.video),
            width=w,
            height=h,
            frames=index + 1,
            last_ms=ms,
            reviewed_entire_video=False,
            events=[],
        ),
    )


def validate(doc):
    if doc["schema"] != "traffic-events/v1" or doc["reviewed_entire_video"] is not True:
        raise ValueError("需要人工看完整段视频后确认 reviewed_entire_video")
    ids = set()
    for event in doc["events"]:
        name, start, end = event["id"], event["start"], event["end"]
        if (
            not isinstance(name, str)
            or not name
            or name in ids
            or not (type(start) is int and type(end) is int and 0 <= start <= end < doc["frames"])
        ):
            raise ValueError(f"事件 ID 或进出帧错误 {name}")
        ids.add(name)
        number = event["number"]
        if number is not None and (
            not isinstance(number, str) or not number.strip() or number != number.strip()
        ):
            raise ValueError(f"{name} 的号码需为整牌字符串，看不清请填 null")
        last = start - 1
        for segment in event["segments"]:
            if not segment:
                raise ValueError(f"{name} 包含空的可定位区间")
            for key, box in segment:
                if type(key) is not int or not last < key <= end:
                    raise ValueError(f"{name} 的关键帧越界或重叠")
                if len(box) != 4 or not (
                    0 <= box[0] < box[2] <= doc["width"] and 0 <= box[1] < box[3] <= doc["height"]
                ):
                    raise ValueError(f"{name} 的车牌框无效")
                last = key


def box_at(event, frame):
    for keys in event["segments"]:
        if keys[0][0] <= frame <= keys[-1][0]:
            for index, (right, box) in enumerate(keys):
                if frame == right:
                    return box
                if right > frame:
                    left, prior = keys[index - 1]
                    t = (frame - left) / (right - left)
                    return [a + t * (b - a) for a, b in zip(prior, box, strict=True)]
    return None


def iou(a, b):
    area = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - area
    return area / union if union else 0


def match(predictions, truth):
    pairs = sorted(
        (-iou(box, target), index, name)
        for index, (_, box) in enumerate(predictions)
        for name, target in truth.items()
    )
    hits = {}
    occupied = set()
    for negative, index, name in pairs:
        if negative > -0.5:
            break
        if index not in hits and name not in occupied:
            hits[index] = name
            occupied.add(name)
    return hits


def infer(worker, image, ms):
    h, w = image.shape[:2]
    worker.stdin.write(struct.pack("<3q", w, h, ms))
    worker.stdin.write(cv2.cvtColor(image, cv2.COLOR_BGR2BGRA).tobytes())
    worker.stdin.flush()
    passes = defaultdict(list)
    confirmed = []
    while True:
        line = worker.stdout.readline()
        if line == b".\n":
            return passes, confirmed
        if not line:
            raise RuntimeError("CPU 推理进程提前退出")
        kind, group, number, *quad = line.decode().split()
        points = list(map(float, quad))
        box = [min(points[::2]), min(points[1::2]), max(points[::2]), max(points[1::2])]
        entry = ("" if number == "-" else number, box)
        (confirmed if kind == "C" else passes[group]).append(entry)


def outcome(row):
    if row["number"] is None:
        return "号码不可判读"
    if row["confirmations"]:
        return "正确确认" if row["confirmations"][0]["number"] == row["number"] else "错误确认"
    for field, label in zip(("sampled", "boxed_frames", "located_frames", "raw_correct_frames"), OUTCOMES):
        if not row[field]:
            return label
    return "读对但未确认"


def score(args):
    doc = json.loads(args.labels.read_text())
    validate(doc)
    if doc["video_sha256"] != digest(args.video):
        raise ValueError("视频摘要和标注不一致")
    if args.interval_ms <= 0:
        raise ValueError("抽帧间隔必须为正整数")
    captured = None
    if args.captured_frames:
        indices = json.loads(args.captured_frames.read_text())
        if not isinstance(indices, list) or any(
            type(i) is not int or not 0 <= i < doc["frames"] for i in indices
        ):
            raise ValueError("设备日志必须是原视频的零基帧号列表")
        if sorted(set(indices)) != indices:
            raise ValueError("设备帧号必须唯一且递增")
        captured = set(indices)
    catalog = json.loads((args.models / "recognizers.json").read_text())
    choice = args.recognizer or catalog["default"]
    names = {r["recognizer"]: r["file"] for r in catalog["recognizers"]}
    detector, reader = args.models / "pose26.onnx", args.models / names[choice]
    args.out.mkdir(parents=True, exist_ok=False)
    rows = {
        e["id"]: dict(
            id=e["id"],
            number=e["number"],
            start=e["start"],
            end=e["end"],
            sampled=0,
            boxed_frames=0,
            located_frames=0,
            raw_correct_frames=0,
            confirmations=[],
        )
        for e in doc["events"]
    }
    next_ms = sampled = false_alarms = 0
    worker = subprocess.Popen([args.worker, detector, reader], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        with (args.out / "frames.jsonl").open("w") as trace:
            for index, ms, image in frames(args.video):
                if list(image.shape[:2]) != [doc["height"], doc["width"]]:
                    raise ValueError("视频尺寸或方向与人工标注不一致")
                if (index not in captured) if captured is not None else (ms < next_ms):
                    continue
                next_ms = ms + args.interval_ms
                sampled += 1
                active = [e for e in doc["events"] if e["start"] <= index <= e["end"]]
                truth = {}
                for e in active:
                    row = rows[e["id"]]
                    row["sampled"] += 1
                    if box := box_at(e, index):
                        row["boxed_frames"] += 1
                        truth[e["id"]] = box
                passes, confirmed = infer(worker, image, ms)
                found, correct = set(), set()
                for predictions in passes.values():
                    for j, name in match(predictions, truth).items():
                        found.add(name)
                        if predictions[j][0] == rows[name]["number"]:
                            correct.add(name)
                for name in found:
                    rows[name]["located_frames"] += 1
                for name in correct:
                    rows[name]["raw_correct_frames"] += 1
                matches = match(confirmed, truth)
                for j, (number, _) in enumerate(confirmed):
                    if j in matches:
                        rows[matches[j]]["confirmations"].append(dict(frame=index, ms=ms, number=number))
                    else:
                        false_alarms += 1
                trace.write(
                    json.dumps(
                        dict(
                            frame=index,
                            ms=ms,
                            active=[e["id"] for e in active],
                            reads=passes,
                            confirmed=confirmed,
                            matched=matches,
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        worker.stdin.close()
        if worker.wait() or index + 1 != doc["frames"] or ms != doc["last_ms"]:
            raise ValueError("完整视频或推理进程校验失败")
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait()
        worker.stdout.close()
    counts = Counter()
    for row in rows.values():
        row["outcome"] = outcome(row)
        counts[row["outcome"]] += 1
    eligible = len(rows) - counts["号码不可判读"]
    summary = dict(
        total_events=len(rows),
        known_numbers=eligible,
        sampled_frames=sampled,
        no_sample_all_events=sum(not r["sampled"] for r in rows.values()),
        first_confirmation_accuracy=counts["正确确认"] / eligible if eligible else None,
        outcomes={k: counts[k] for k in (*OUTCOMES, "号码不可判读")},
        unmatched_confirmations=false_alarms,
        repeated_confirmations=sum(max(0, len(r["confirmations"]) - 1) for r in rows.values()),
        video_sha256=doc["video_sha256"],
        labels_sha256=digest(args.labels),
        model=choice,
        weights={p.name: digest(p) for p in sorted(args.models.glob("*.onnx"))},
        interval_ms=args.interval_ms if captured is None else None,
        captured_frames_sha256=digest(args.captured_frames) if captured is not None else None,
    )
    save(args.out / "events.json", list(rows.values()))
    save(args.out / "summary.json", summary)
    for k, v in summary["outcomes"].items():
        print(f"{k}  {v}")
    rate = summary["first_confirmation_accuracy"]
    print(
        f"首次确认整牌正确  {counts['正确确认']}/{eligible}  " + (f"{rate:.2%}" if rate is not None else "—")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action in ("init", "score"):
        cmd = commands.add_parser(action)
        cmd.add_argument("video", type=Path)
        cmd.add_argument("labels", type=Path)
        if action == "score":
            cmd.add_argument("--out", type=Path, required=True)
            cmd.add_argument("--worker", type=Path, required=True)
            cmd.add_argument("--models", type=Path, required=True)
            cmd.add_argument("--recognizer")
            sampling = cmd.add_mutually_exclusive_group()
            sampling.add_argument("--interval-ms", type=int, default=300)
            sampling.add_argument("--captured-frames", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    (initialize if args.command == "init" else score)(args)


if __name__ == "__main__":
    main()
