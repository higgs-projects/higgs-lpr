"""Verify the actual pixels consumed by each OCR protocol, including historical runs."""

import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from training.checks.test_tasks import fixtures
from training.cli import parse_args
from training.data.commands import check_data
from training.data.library.storage import ArchiveImage
from training.data.manifest import SceneIndex, audit, load, records, rectification_metadata, samples
from training.data.paths import settings
from training.data.tasks import check_tasks
from training.evaluate import evaluate
from training.inference import rectify
from training.recognition import INPUTS


class RectificationTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(tmp).resolve()
        self.enterContext(patch.dict(os.environ, {"PLATE_ROOT": str(self.root)}, clear=True))
        cfg = settings()
        fixtures(cfg)
        self.data = cfg.tasks["recognition"]
        self.args = parse_args(["train", "--run", "trial", "--target", "recognition"])
        self.scenes = self.args.scenes

    def hide_crops(self):
        for split in ("train", "val", "test"):
            folder = self.data / split / "images" / "rectified"
            folder.rename(folder.with_name("hidden"))

    def test_check_without_png_validates_the_actual_scene(self):
        tasks = parse_args(["check"]).tasks
        report = check_tasks(tasks, published=False)
        for key, counts in report.items():
            metadata = tasks[key] / "metadata"
            metadata.mkdir()
            (metadata / "dataset.json").write_text(json.dumps(dict(task=key, splits=counts)))
        self.hide_crops()
        self.assertEqual(check_data(parse_args(["check"])), report)
        self.assertEqual(audit(self.data), report["recognition"])
        args = parse_args(["check", "--source", "recognition"])
        self.assertEqual(check_data(args)["recognition"], report["recognition"])
        standalone = parse_args(["check", "--data", str(self.data)])
        self.assertEqual(check_data(standalone), report["recognition"])
        with patch.object(ArchiveImage, "read_bytes", return_value=b"corrupt"):
            for check in (args, standalone):
                with self.assertRaisesRegex(ValueError, "unreadable image"):
                    check_data(check)

    def test_crop_mode_recreates_png_before_resize(self):
        originals = [load(path) for path, _ in records(self.data, "train")]
        self.hide_crops()
        np.testing.assert_array_equal(next(samples(self.data, "train")).read((160, 64)), originals[0])
        args = parse_args(
            [
                "train",
                "--run",
                "trial",
                "--target",
                "recognition",
                "--rectification",
                "crop",
                "--data",
                str(self.data),
            ]
        )
        self.assertEqual(check_data(args)["train"]["plates"], 3)
        rebuilt = samples(args.data, "train", scenes=args.scenes, rectification=args.rectification)
        for sample, original in zip(rebuilt, originals, strict=True):
            for size in ((160, 64), (168, 48), (224, 224)):
                np.testing.assert_array_equal(sample.read(size), cv2.resize(original, size))
        for split in ("train", "val", "test"):
            self.assertFalse((self.data / split / "images/rectified").exists())

    def test_projection_uses_original_pixels_at_each_model_size(self):
        image, scene = next(records(self.scenes, "train"))
        path, row = next(records(self.data, "train"))
        png = load(path)
        path.rename(path.with_suffix(".unused"))
        data = parse_args(["train", "--run", "trial", "--target", "recognition", "--data", str(self.data)])
        self.assertEqual(check_data(data)["train"]["plates"], 3)
        first, second, independent = samples(self.data, "train", scenes=self.scenes)
        self.assertEqual(first.scene_sha256, row["scene_sha256"])
        self.assertIsNone(independent.corners)
        np.testing.assert_array_equal(
            independent.read((168, 48)), cv2.resize(load(independent.path), (168, 48))
        )
        for name, spec in INPUTS.items():
            with self.subTest(name=name):
                expected = rectify(load(image), scene["plates"][0]["corners"], spec.size)
                np.testing.assert_array_equal(first.read(spec.size), expected)
                if spec.size != (160, 64):
                    self.assertFalse(np.array_equal(expected, cv2.resize(png, spec.size)))
        selected = list(samples(self.data, "train", scenes=self.scenes, sources={"crpd"}, selection={1}))
        self.assertEqual(selected, [second])

    def test_plate_index_and_scene_integrity(self):
        image, scene = next(records(self.scenes, "train"))
        _, row = next(records(self.data, "train"))
        quad = [[20, 60], [119, 63], [120, 110], [24, 109]]
        scene["plates"].append(dict(scene["plates"][0], number="京Z90000", corners=quad))
        row.update(plate_index=1, plates=[dict(row["plates"][0], number="京Z90000", color="蓝")])
        with patch("training.data.manifest.records", return_value=[(image, scene)]):
            index = SceneIndex(self.scenes, "train")
            sample = index.resolve(row)
        np.testing.assert_array_equal(sample.read((224, 224)), rectify(load(image), quad, (224, 224)))
        self.assertGreaterEqual(sample.color, 0)
        for change in (dict(plate_index=0), dict(plate_index=-1), dict(source="ccpd2019"), dict(split="val")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                index.resolve({**row, **change})
        with self.assertRaisesRegex(ValueError, "Missing parent"):
            SceneIndex(self.scenes, "val").resolve(row)
        with (
            patch.object(ArchiveImage, "read_bytes", return_value=b"changed"),
            self.assertRaisesRegex(ValueError, "Scene changed"),
        ):
            sample.read((168, 48))

    def test_evaluation_follows_run_protocol(self):
        run = self.root / "trial"
        run.mkdir()
        size = INPUTS["translprnet"].size
        data = {"recognition": {"test": {"plates": 3}}}
        meta = dict(data=data, artifacts={}, checkpoints={"recognition": "digest"})
        png = load(next(records(self.data, "test"))[0])
        self.hide_crops()
        for mode in ("legacy", "crop", "scene"):
            with self.subTest(mode=mode), patch("training.evaluate.RecognitionModel") as model:
                if mode != "legacy":
                    meta["rectification"] = rectification_metadata(
                        self.scenes if mode == "scene" else None, size
                    )
                (run / "run.json").write_text(json.dumps(meta))
                args = parse_args(["evaluate", "--run", "trial"], output=self.root)
                self.assertEqual(args.scenes, self.scenes)
                model.return_value.size = size
                model.return_value.recognizer = "translprnet"
                model.return_value.read.return_value = ("", None, 0.0)
                with redirect_stdout(StringIO()):
                    evaluate(run, None, data, tasks=args.tasks, scenes=args.scenes)
                got = model.return_value.read.call_args_list[0].args[0]
                expected = next(samples(self.data, "test", scenes=self.scenes)).read(size)
                np.testing.assert_array_equal(got, expected if mode == "scene" else png)
                self.assertEqual(model.return_value.read.call_count, 3)
                report = json.loads((run / "test.json").read_bytes())
                self.assertEqual(report.get("rectification"), meta.get("rectification"))
        self.assertFalse((self.data / "test/images/rectified").exists())
        with (self.scenes["test"] / "labels.jsonl").open("a") as out:
            out.write(" ")
        with (
            patch("training.evaluate.RecognitionModel") as model,
            self.assertRaisesRegex(ValueError, "scene manifests changed"),
        ):
            model.return_value.size = size
            evaluate(run, None, data, tasks=args.tasks, scenes=args.scenes)
