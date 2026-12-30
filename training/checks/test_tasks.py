"""Task routing, crop lineage and independent evaluation with tiny generated images."""

import hashlib
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np

from training.cli import parse_args
from training.data.color import prepare
from training.data.commands import check_data
from training.data.library import ARCHIVES
from training.data.library.__main__ import describe
from training.data.library.mixed import project_image
from training.data.manifest import SPLITS, audit, load, number_id, record, records, write_line
from training.data.paths import settings
from training.data.tasks import check_tasks
from training.evaluate import evaluate
from training.inference import rectify


def add_image(folder, raw, row):
    path = folder / row["image"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    with (folder / "labels.jsonl").open("a") as out:
        write_line(out, row)


def fixtures(cfg):
    """Build the same ZIP-backed scenes and rectified manifests used by lpr/v2."""
    rng = np.random.default_rng(8)
    quad = [[4, 6], [100, 4], [101, 47], [6, 52]]
    originals = cfg.root / "originals"
    originals.mkdir()
    with ZipFile(originals / ARCHIVES["crpd"], "w") as archive:
        for i, split in enumerate(SPLITS):
            detector = cfg.tasks["detector"] / split
            detector.mkdir(parents=True)
            recognition = cfg.tasks["recognition"] / split
            with (detector / "labels.jsonl").open("w") as out:
                for letter in "AB":
                    photo = rng.integers(0, 256, (128, 160, 3), np.uint8)
                    raw = cv2.imencode(".jpg", photo)[1].tobytes()
                    name = f"single/{letter}{i}.jpg"
                    archive.writestr(name, raw)
                    plate = dict(number=f"京{letter}1122{i}", color=None, corners=quad, double_row=False)
                    item = dict(
                        member=name,
                        source="crpd",
                        subset="single",
                        origin_split=split,
                        width=160,
                        height=128,
                        sha256=hashlib.sha256(raw).hexdigest(),
                        plates=[plate],
                    )
                    _, _, scene, crops = project_image(split, item, raw)
                    write_line(out, scene)
                    for crop, data in crops:
                        add_image(recognition, data, crop)
            raw = cv2.imencode(".png", rng.integers(0, 256, (50, 100, 3), np.uint8))[1].tobytes()
            key = hashlib.sha256(raw).hexdigest()
            number = f"京C1111{i}"
            plate = dict(number=number, corners=None, color=None)
            row = record("original.png", key, 100, 50, [plate], split=split, kind="crop", source="fixture")
            if split != "test":
                plate["color"] = "蓝"
                row["color_source"] = "color"
                label = dict(number=None, corners=None, color="蓝", number_sha256=number_id(number))
                add_image(cfg.tasks["color"] / split, raw, dict(row, kind="color", plates=[label]))
            add_image(recognition, raw, row)


class TaskTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        env = patch.dict(os.environ, {"PLATE_ROOT": str(self.root)}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.cfg = settings()
        fixtures(self.cfg)
        self.tasks = parse_args(["check"]).tasks
        self.report = check_tasks(self.tasks, published=False)
        for key, counts in self.report.items():
            meta = self.tasks[key] / "metadata"
            meta.mkdir()
            (meta / "dataset.json").write_text(json.dumps(dict(task=key, splits=counts)))

    def test_task_manifests(self):
        self.assertEqual(check_tasks(self.tasks), self.report)
        for split in SPLITS:
            scenes = {r["sha256"]: (p, r) for p, r in records(self.tasks["detector"], split)}
            crops = list(records(self.tasks["recognition"], split))
            self.assertEqual((len(scenes), len(crops)), (2, 3))
            for path, row in crops:
                self.assertEqual(row["kind"], "crop")
                self.assertIsNone(row["plates"][0]["corners"])
                if "scene_sha256" in row:
                    src, scene = scenes[row["scene_sha256"]]
                    np.testing.assert_array_equal(
                        load(path), rectify(load(src), scene["plates"][0]["corners"])
                    )
                else:
                    self.assertEqual(row["plates"][0]["color"], None if split == "test" else "蓝")

    def test_bmp_negative_is_only_a_detector_example(self):
        folder = self.tasks["detector"] / "train"
        raw = cv2.imencode(".bmp", np.zeros((64, 120, 3), np.uint8))[1].tobytes()
        sha = hashlib.sha256(raw).hexdigest()
        image = f"{sha}.bmp"
        (folder / image).write_bytes(raw)
        with (folder / "labels.jsonl").open("a", encoding="utf-8") as stream:
            write_line(stream, record(image, sha, 120, 64, [], split="train", source="fixture"))
        result = check_tasks(self.tasks, published=False)
        self.assertEqual(result["detector"]["train"]["images"], 3)
        self.assertEqual(result["detector"]["train"]["plates"], 2)
        self.assertEqual(result["recognition"], self.report["recognition"])

    def test_routing(self):
        for key in ("detector", "recognition"):
            a = parse_args(["train", "--run", "one", "--target", key])
            self.assertEqual(a.tasks, {key: self.tasks[key]})
        a = parse_args(["train", "--run", "pair", "--parallel", "--color", "--cblprd"])
        self.assertEqual(set(a.tasks), {"detector", "recognition"})
        self.assertEqual(a.color, self.tasks["color"])
        self.assertEqual(a.cblprd, self.cfg.tasks["cblprd"])
        self.assertEqual(parse_args(["check", "--source", "detection"]).tasks.keys(), {"detector"})
        self.assertEqual(
            parse_args(["check", "--source", "recognition"]).tasks.keys(), {"recognition", "color"}
        )
        self.assertFalse(
            parse_args(["train", "--run", "legacy", "--data", str(self.tasks["detector"])]).tasks
        )

    def test_standalone_manifest_integrity(self):
        root = self.tasks["recognition"]
        args = parse_args(["check", "--data", str(root)])
        self.assertEqual(check_data(args), self.report["recognition"])
        labels = root / "train/labels.jsonl"
        labels.write_text(labels.read_text().replace('"fixture"', '"replaced"'))
        with self.assertRaisesRegex(ValueError, "changed since publication"):
            check_data(args)

    def test_manifest_paths_cannot_escape_the_split(self):
        root = self.tasks["recognition"]
        labels = root / "train/labels.jsonl"
        row = json.loads(labels.read_text().splitlines()[0])
        (root / "train/link.png").symlink_to(root / "test/original.png")
        for path in ("../test/original.png", "link.png"):
            labels.write_text(json.dumps(dict(row, image=path)))
            with self.assertRaisesRegex(ValueError, "relative"):
                next(records(root, "train"))

    def test_parent_mismatch(self):
        labels = self.tasks["recognition"] / "train/labels.jsonl"
        rows = list(map(json.loads, labels.read_text().splitlines()))
        rows[0]["scene_sha256"] = "0" * 64
        labels.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaisesRegex(ValueError, "parent scene"):
            check_tasks(self.tasks, published=False)

    def test_active_supplements(self):
        for key in ("cblprd", "color"):
            self.assertEqual(parse_args(["check", "--source", key]).tasks, {key: self.cfg.tasks[key]})
        a = parse_args(
            ["train", "--run", "custom", "--data", str(self.tasks["recognition"]), "--color", "--cblprd"]
        )
        self.assertEqual((a.color, a.cblprd), (self.tasks["color"], self.cfg.tasks["cblprd"]))

    def test_color_overlapping_validation_is_blocked(self):
        color = self.tasks["color"]
        prepare(color, self.tasks["recognition"])
        path = color / "val/labels.jsonl"
        row = json.loads(path.read_text())
        row["plates"][0]["number_sha256"] = number_id("京A11220")
        path.write_text(json.dumps(row))
        (color / "metadata/dataset.json").unlink()
        with self.assertRaisesRegex(ValueError, "overlaps"):
            prepare(color, self.tasks["recognition"])

    def test_missing_color_or_fabricated_ocr_fails(self):
        path = self.tasks["color"] / "train/labels.jsonl"
        row = json.loads(path.read_text())
        for change in (dict(number="京A11110"), dict(color=None), dict(corners=[[1, 1]] * 4)):
            invalid = dict(row, plates=[row["plates"][0] | change])
            path.write_text(json.dumps(invalid))
            with self.assertRaises(ValueError):
                audit(self.tasks["color"], splits=("train", "val"), color_only=True)

    def test_mismatched_color(self):
        labels = self.tasks["recognition"] / "train/labels.jsonl"
        rows = list(map(json.loads, labels.read_text().splitlines()))
        next(r for r in rows if r.get("color_source"))["plates"][0]["color"] = "绿"
        labels.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaisesRegex(ValueError, "colour source"):
            check_tasks(self.tasks, published=False)

    def test_release_uses_recognition_even_with_legacy_counts(self):
        counts = {"reader/train/crpd": 2, "detector/train/crpd": 2}
        mixed = self.root / "metadata/mixed.json"
        mixed.parent.mkdir(exist_ok=True)
        mixed.write_text(json.dumps(dict(counts=counts)))
        with patch("training.data.library.__main__.PROTOCOLS", {}):
            describe(self.root)
        release = json.loads((self.root / "metadata/release.json").read_bytes())
        dataset = json.loads((self.tasks["recognition"] / "metadata/dataset.json").read_bytes())
        self.assertEqual(dataset["task"], "recognition")
        self.assertEqual(release["tasks"]["recognition"], dataset["splits"])
        self.assertEqual(release["mixed"]["counts"], {"recognition/train/crpd": 2, "detector/train/crpd": 2})
        self.assertEqual(json.loads(mixed.read_bytes())["counts"], counts)

    def test_legacy_recognition_metadata_is_read_only(self):
        folder = self.tasks["recognition"]
        path = folder / "metadata/dataset.json"
        previous = json.loads(path.read_bytes())
        previous["task"] = "reader"
        path.write_text(json.dumps(previous))
        run = self.root / "previous"
        run.mkdir()
        old_data = {"reader": previous["splits"]}
        meta = dict(data=old_data, artifacts={}, checkpoints={"reader": "digest"})
        (run / "run.json").write_text(json.dumps(meta))
        with patch("training.data.paths.OUTPUT", self.root):
            args = parse_args(["evaluate", "--run", "previous"])
        self.assertEqual(args.tasks, {"recognition": folder})
        data = check_tasks(args.tasks)
        with patch("training.evaluate.RecognitionModel") as model, redirect_stdout(StringIO()):
            model.return_value.recognizer = "spatial_attention"
            model.return_value.read.return_value = ("京C11112", "蓝", 1.0)
            evaluate(run, None, data, tasks=args.tasks)
        report = json.loads((run / "test.json").read_bytes())
        self.assertIn("recognition_accuracy", report["metrics"])
        self.assertEqual(report["counts"]["rectified"], 2)
        self.assertEqual(json.loads(path.read_bytes()), previous)
        self.assertEqual(json.loads((run / "run.json").read_bytes()), meta)

    def test_pair_scored_once(self):
        run = self.root / "run"
        run.mkdir()
        tasks = parse_args(["train", "--run", "both"]).tasks
        data = {k: self.report[k] for k in tasks}
        (run / "run.json").write_text(json.dumps(dict(data=data, artifacts={}, checkpoints=list(tasks))))
        with (
            patch("training.evaluate.RecognitionModel") as recognition,
            patch("training.evaluate.Detector") as detector,
            redirect_stdout(StringIO()),
        ):
            detector.return_value.detect.return_value = []
            recognition.return_value.recognizer = "spatial_attention"
            recognition.return_value.read.return_value = ("京C11112", "蓝", 1.0)
            evaluate(run, None, data, tasks=tasks)
        report = json.loads((run / "test.json").read_bytes())
        self.assertEqual(report["counts"]["rectified"], 2)
        self.assertEqual(report["counts"]["crops"], 1)
        self.assertEqual(report["metrics"]["crop_accuracy"], 1.0)
        self.assertEqual(recognition.return_value.read.call_count, 3)
        self.assertEqual(detector.return_value.detect.call_count, 2)
