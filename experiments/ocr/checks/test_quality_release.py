import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from experiments.ocr.quality.blind import SCHEMA
from experiments.ocr.quality.freeze import freeze
from experiments.ocr.scoring import protocol, score
from training import file_sha256
from training.artifacts import write_json
from training.benchmark import benchmark
from training.data.quality import SOURCES, quality_index
from training.recognition import INPUTS


class QualityReleaseTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name)
        self.run = root / "blind-01"
        for folder in (root / "benchmarks", root / "metadata", self.run):
            folder.mkdir()
        self.specs = {}
        with closing(sqlite3.connect(self.run / "review.sqlite")) as db, db:
            db.executescript(SCHEMA)
            for i, key in enumerate(SOURCES):
                split = "holdout" if key == "clpd" else "test"
                index = root / "datasets" / key / "index.jsonl"
                index.parent.mkdir(parents=True)
                row = dict(
                    source=key,
                    origin_split=split,
                    subset="multi",
                    sha256="image",
                    height=32,
                    width=100,
                    plates=[
                        dict(number=None),
                        dict(number="京A12345", corners=[[1, 1], [90, 1], [90, 29], [1, 29]]),
                    ],
                )
                index.write_text(json.dumps(dict(row, origin_split="train")) + "\n" + json.dumps(row) + "\n")
                spec = dict(
                    origin_split=split, plates=2, index_sha256=file_sha256(index), groups={"multi": 1}
                )
                self.specs[key] = spec
                write_json(root / "benchmarks" / f"{key}.json", spec)
                db.execute("INSERT INTO protocols VALUES (?,?)", (key, json.dumps(spec)))
                for j, (grade, reading) in enumerate([("D", "?"), ("C", "?A")]):
                    view = 2 * i + j + 1
                    db.execute(
                        "INSERT INTO views VALUES (?,?,?,'file','image','[]',?)", (view, str(view), key, j)
                    )
                    db.execute("INSERT INTO samples VALUES (?,2,?,'multi',?,'')", (key, j, view))
                    db.execute("INSERT INTO reads VALUES (?,?,?,'sha','utc')", (view, grade, reading))
        write_json(root / "metadata/release.json", dict(benchmarks=self.specs))

    def test_same_denominators_and_plate_positions_for_both_evaluators(self):
        net = "spatial_attention"
        model = Mock(recognizer=net, size=INPUTS[net].size, alphabet="#京A12345", path=Path(__file__))
        model.read.return_value = "京A12345", None, 1
        args = SimpleNamespace(library_root=self.root)
        image = np.zeros((32, 100, 3), np.uint8)
        with (
            patch("training.benchmark.RecognitionModel", return_value=model),
            patch("training.benchmark.load_image", return_value=image),
            patch("experiments.ocr.scoring.load_image", return_value=image),
        ):
            before = benchmark(self.root, "crpd")
            freeze(self.root, self.run)
            after = benchmark(self.root, "crpd")
            paired = score(args, net, "crpd", protocol(args, "crpd", None), {"one": model})["one"]
        quality = after.pop("quality")
        self.assertEqual(before, after)
        self.assertEqual(quality, paired["quality"])
        groups = quality["groups"]
        self.assertEqual(groups["D"], groups["excluded"])
        self.assertEqual(groups["D"]["exact"], 0)
        self.assertEqual(groups["C"], groups["filtered"])
        self.assertEqual(groups["C"]["accuracy"], 1.0)
        self.assertEqual(groups["C"]["coverage"], 0.5)
        self.assertIsNone(groups["A+B"]["accuracy"])
        self.assertEqual(model.read.call_count, 3)
        with self.assertRaises(FileExistsError):
            freeze(self.root, self.run)
        with self.assertRaises(ValueError):
            quality_index(self.root, "crpd", dict(self.specs["crpd"], origin_split="train"))
        (self.root / "quality/crpd.jsonl").write_text("")
        with self.assertRaises(ValueError):
            quality_index(self.root, "crpd", self.specs["crpd"])

    def test_incomplete_release_is_not_published(self):
        with closing(sqlite3.connect(self.run / "review.sqlite")) as db, db:
            db.execute("DELETE FROM reads WHERE view_id=1")
        with self.assertRaises(ValueError):
            freeze(self.root, self.run)
        self.assertFalse((self.root / "quality").exists())
