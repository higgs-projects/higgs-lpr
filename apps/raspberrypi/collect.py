"""Offline Raspberry Pi camera capture and incremental export for Higgs LPR."""

import argparse
import hashlib
import json
import math
import sqlite3
import threading
import time
import uuid
import zipfile
from contextlib import closing
from pathlib import Path

import cv2

from training import MODELS, file_sha256
from training.inference import Detector, RecognitionModel, rectify
from training.recognition import ONNX_RECOGNIZERS


def positive(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("间隔须大于零")
    return seconds


def live_frames(camera):
    """One pending frame. The acquisition thread owns and releases the camera."""
    changed = threading.Condition()
    stopped = threading.Event()
    latest = None
    received = 0
    failure = None

    def acquire():
        nonlocal received, latest, failure
        try:
            while not stopped.is_set():
                ok, frame = camera.read()
                if not ok:
                    raise OSError("摄像头画面读取失败")
                sample = (time.monotonic(), time.time_ns() // 1_000_000, frame)
                with changed:
                    received += 1
                    latest = sample
                    changed.notify()
        except Exception as exc:
            with changed:
                failure = exc
                changed.notify()
        finally:
            camera.release()

    worker = threading.Thread(target=acquire, name="camera", daemon=True)
    worker.start()
    consumed = 0
    try:
        while True:
            with changed:
                changed.wait_for(lambda: received != consumed or failure is not None)
                if received == consumed:
                    raise OSError("摄像头停止取帧，已保存的样本仍可导出") from failure
                consumed = received
                sample = latest
            yield consumed, *sample
    finally:
        stopped.set()
        worker.join(timeout=2)


def video_frames(camera, fps):
    try:
        index = 0
        while True:
            ok, frame = camera.read()
            if not ok:
                if index == 0:
                    raise OSError("视频没有可读帧")
                return
            yield index + 1, index / fps, time.time_ns() // 1_000_000, frame
            index += 1
    finally:
        camera.release()


def capture(args, db):
    cv2.setNumThreads(1)
    detector = Detector(MODELS)
    reader = RecognitionModel(MODELS, recognizer=args.recognizer)
    weights = file_sha256(reader.path)
    camera = cv2.VideoCapture(str(args.video) if args.video else args.camera)
    if not camera.isOpened():
        camera.release()
        raise SystemExit("无法打开摄像头或视频")
    if args.video:
        fps = camera.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            camera.release()
            raise SystemExit("视频帧率不可用")
        frames = video_frames(camera, fps)
    else:
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        camera.set(cv2.CAP_PROP_FPS, args.fps)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        print(f"相机协商 {camera.get(cv2.CAP_PROP_FRAME_WIDTH):g}×{camera.get(cv2.CAP_PROP_FRAME_HEIGHT):g}"
              f" @ {camera.get(cv2.CAP_PROP_FPS):g} FPS", flush=True)
        frames = live_frames(camera)
    seen = {}
    next_sample = 0
    last_report = time.monotonic()
    last_sequence = processed = 0
    with closing(frames):
        for sequence, now, timestamp, frame in frames:
            elapsed = time.monotonic() - last_report
            if not args.video and elapsed >= 5:
                total = sequence - 1 - last_sequence
                print(f"取帧 {total / elapsed:.1f} FPS，处理 {processed / elapsed:.1f} FPS，"
                      f"跳过 {total - processed}/{total} 帧", flush=True)
                last_report, last_sequence, processed = time.monotonic(), sequence - 1, 0
            if now < next_sample:
                continue
            next_sample = now + args.interval
            processed += 1
            height, width = frame.shape[:2]
            if not (10 <= width <= 8192 and 10 <= height <= 8192 and width * height <= 24000000):
                raise SystemExit("画面尺寸超过采集包范围，请降低输入分辨率")
            seen = {key: until for key, until in seen.items() if until > now}
            candidates = []
            keys = []
            for quad, _, double in sorted(detector.detect(frame), key=lambda hit: hit[1], reverse=True):
                number, color, _ = reader.read(rectify(frame, quad, reader.size), double_row=double)
                keys.append(number or "unread")
                plate = dict(predicted=number, number=number, color=color or "", doubleRow=double, fallback=False,
                             corners=(quad / [width, height]).clip(0, 1).tolist())
                if not number:
                    plate["problem"] = "未读出号码"
                candidates.append(plate)
            if not candidates and args.keep_misses:
                keys.append("miss")
                candidates.append(dict(predicted="", number="", color="", doubleRow=False, fallback=False,
                                       corners=[], problem="未定位"))
            fresh = next((i for i, key in enumerate(keys) if key not in seen), None)
            if fresh is None:
                continue
            primary = candidates.pop(fresh)
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok or encoded.nbytes > 16 << 20:
                raise SystemExit("JPEG 编码失败或超出采集包大小限制")
            data = encoded.tobytes()
            sample = dict(id=str(uuid.uuid4()), platform="raspberrypi", source="视频采集" if args.video else "车载相机",
                          model=reader.recognizer, weights=weights, capturedAt=timestamp, history=False,
                          width=width, height=height, sha256=hashlib.sha256(data).hexdigest(), **primary)
            if candidates:
                sample["additionalPlates"] = candidates
            with db:
                db.execute("INSERT INTO samples(metadata, jpeg) VALUES (?, ?)",
                           (json.dumps(sample, ensure_ascii=False), data))
            seen.update(dict.fromkeys(keys, now + args.cooldown))
            print(f"{sample['id']}  {primary['number'] or primary.get('problem')}", flush=True)


def export(db, folder):
    folder.mkdir(parents=True, exist_ok=True)
    last = db.execute("SELECT max(rowid) FROM samples WHERE exported=0").fetchone()[0]
    while last is not None:
        # Serialize concurrent exporters. Publish a complete ZIP before marking rows.
        with db:
            db.execute("BEGIN IMMEDIATE")
            rows = db.execute("SELECT rowid,metadata FROM samples WHERE exported=0 AND rowid<=? "
                              "ORDER BY rowid LIMIT 250", (last,)).fetchall()
            if not rows:
                return
            items = [json.loads(meta) for _, meta in rows]
            destination = folder / f"higgs-pi-{items[0]['id']}.zip"
            temporary = destination.with_suffix(".partial")
            try:
                with zipfile.ZipFile(temporary, "w", allowZip64=False) as archive:
                    archive.writestr("samples.json", json.dumps({"schema": "higgs.capture/v1", "samples": items},
                                                               ensure_ascii=False).encode())
                    for (rowid, _), item in zip(rows, items, strict=True):
                        data, = db.execute("SELECT jpeg FROM samples WHERE rowid=?", (rowid,)).fetchone()
                        if hashlib.sha256(data).hexdigest() != item["sha256"]:
                            raise ValueError("采集图片摘要不一致")
                        archive.writestr(f"images/{item['id']}.jpg", data)
                with zipfile.ZipFile(temporary) as archive:
                    if archive.testzip() is not None:
                        raise ValueError("导出 ZIP 校验失败")
                temporary.replace(destination)
                db.executemany("UPDATE samples SET exported=1 WHERE rowid=?", [(i,) for i, _ in rows])
            finally:
                temporary.unlink(missing_ok=True)
        print(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=Path.home() / "higgs-capture" / "samples.sqlite")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("capture")
    source = run.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0)
    source.add_argument("--video", type=Path)
    run.add_argument("--recognizer", choices=ONNX_RECOGNIZERS)
    run.add_argument("--fps", type=positive, default=30, help="请求摄像头帧率")
    run.add_argument("--interval", type=positive, default=0, help="可选推理最小间隔（秒），默认不限速")
    run.add_argument("--cooldown", type=positive, default=30)
    run.add_argument("--keep-misses", action="store_true")
    commands.add_parser("export").add_argument("folder", type=Path)
    args = parser.parse_args()
    args.store.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(args.store, timeout=90)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS samples(metadata TEXT NOT NULL, jpeg BLOB NOT NULL, "
                   "exported INTEGER NOT NULL DEFAULT 0)")
        if args.command == "export":
            export(db, args.folder)
        else:
            try:
                capture(args, db)
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
