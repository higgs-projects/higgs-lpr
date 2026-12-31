"""Small real ZIPs exercise the same supplement manifests on archive and extracted layouts."""

import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np

from training import file_sha256
from training.checks.test_tasks import fixtures
from training.cli import parse_args
from training.data.library.storage import COLOR, FUNCTION, PERFORMANCE
from training.data.manifest import samples
from training.data.paths import settings
from training.data.supplements import build, scan
from training.data.tasks import check_tasks
from training.data.unpack import unpack_index
from training.sampling.recipe import load_recipe
from training.sampling.sampler import epoch_order, prepare
from training.sampling.samples import training_samples


class SupplementTests(unittest.TestCase):
    @staticmethod
    def photo(x):
        return cv2.imencode(".jpg", np.full((64, 128, 3), x, np.uint8))[1].tobytes()

    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(tmp).resolve()
        self.enterContext(patch.dict(os.environ, {"PLATE_ROOT": tmp}, clear=True))
        fixtures(settings())
        (self.root / "datasets").mkdir(exist_ok=True)
        originals = self.root / "originals"
        stage = self.root / "tmp"
        (stage / "originals").mkdir(parents=True)
        with ZipFile(originals / COLOR, "w") as z:
            z.writestr("train/blue/a.jpg", self.photo(10))
            z.writestr("train/blue/b.jpg", self.photo(10))
            z.writestr("val/yellow/c.jpg", self.photo(11))
        for i, name in enumerate(FUNCTION):
            with ZipFile(originals / name, "w") as z:
                number = ("宁A12345", "京A11221", "使12345")[i]
                z.writestr(f"function/汽车/{number}.JPG", self.photo(20 + i))
        with ZipFile(originals / PERFORMANCE, "w") as z:
            z.writestr("performance/运动模糊/运动_2/2_0001.jpg", self.photo(40))
        with patch("training.data.supplements.Detector") as detector:
            self.enterContext(
                patch("training.data.supplements.detector_path", return_value=originals / COLOR)
            )
            quad = np.array([[1, 1], [120, 1], [120, 60], [1, 60]])
            detector.return_value.detect.return_value = [(quad, 0.8, False)]
            scan(self.root, stage)
            for source in ("openits", "plate_color"):
                build(self.root, stage, source, (set(), set()), set(), {})
                (stage / "datasets" / source).rename(self.root / "datasets" / source)
        self.folder = self.root / "datasets/openits"

    def test_usable_from_zip_and_disk(self):
        folder = self.root / "datasets/plate_color"
        first = check_tasks({"color": folder})
        self.assertEqual(first["color"]["train"]["images"], 1)
        info = json.loads((self.folder / "dataset.json").read_bytes())
        self.assertEqual(info["performance"], {"运动模糊": 1})
        self.assertEqual(info["excluded"], {"unsupported_number": 1})
        original = next(samples(self.folder, "train")).read((80, 32))
        for key in ("plate_color", "openits"):
            unpack_index(self.root, key, 0)
        self.assertEqual(first, check_tasks({"color": folder}))
        extracted = next(samples(self.folder, "train"))
        self.assertIsInstance(extracted.path, Path)
        np.testing.assert_array_equal(original, extracted.read((80, 32)))

    def test_balanced_keeps_holdouts_out_and_visits_every_eligible_plate_once(self):
        extra = self.root / "extra"
        extra.mkdir()
        (extra / "val.txt").write_text("v.jpg 冀A11001 普通蓝牌\n")
        (extra / "train.txt").write_text("t.jpg 浙A22222 普通蓝牌\n")
        (extra / "v.jpg").write_bytes(self.photo(50))
        (extra / "t.jpg").write_bytes(self.photo(60))
        path = Path(load_recipe("balanced")["path"])
        recipe = self.root / "balanced.toml"
        recipe.write_text(
            path.read_text()
            .replace('sources = ["ccpd2019", "ccpd2020", "crpd"]', "")
            .replace("262144", "32")
            .replace("131072", "16")
        )
        args = parse_args(
            [
                "train",
                "--target",
                "recognition",
                "--run",
                "sample",
                "--recipe",
                str(recipe),
                "--cblprd",
                str(extra),
            ]
        )
        info = prepare(args, args.tasks["recognition"], self.root, [1])
        self.assertEqual(info["openits"]["included"], 1)
        self.assertEqual(info["openits"]["excluded"], [1])
        (self.root / "run.json").write_text(json.dumps({"sampling": info}))
        args.data = args.tasks["recognition"]
        rows = list(training_samples(args, self.root))
        order = epoch_order(self.root, 1, len(rows))
        counts = Counter(rows[i].number for i in order)
        self.assertEqual(max(Counter(rows[i].number for i in order if i < info["real"]).values()), 5)
        self.assertEqual(
            (len(order), counts["浙A22222"], counts["宁A12345"], counts["京A11221"]), (32, 16, 1, 0)
        )
        path = self.folder / "train/labels.jsonl"
        self.assertEqual(file_sha256(path), info["openits"]["sha256"])
        with path.open("a") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "OpenITS manifest"):
            list(training_samples(args, self.root))
