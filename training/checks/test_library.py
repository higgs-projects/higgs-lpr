"""Split isolation, archive access, sampling and source evaluation for lpr/v2."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np

from training.benchmark import measure, metrics, targets
from training.data.library import ARCHIVES
from training.data.library.catalog import normalize_corners, road_labels
from training.data.library.mixed import exclusion, reserve, role
from training.data.manifest import records
from training.data.paths import settings
from training.recognition.samples import select_prefixes


class LibraryTests(unittest.TestCase):
    def test_source_roles(self):
        row = dict(
            source="ccpd2019", origin_split="unassigned", subset="base", plates=[dict(number="京A12345")]
        )
        split = role(row)
        self.assertIn(split, ("val", "train"))
        self.assertEqual(role(dict(row, sha256="different")), split)
        self.assertEqual(role(dict(row, subset="weather")), "holdout")
        self.assertEqual(role(dict(row, subset="np", plates=[])), "holdout")
        self.assertIsNone(role(dict(source="cblprd", origin_split="train")))
        self.assertEqual(role(dict(source="cblprd", origin_split="val")), "holdout")

    def test_whole_multi_plate_scene_is_reserved_even_with_missing_labels(self):
        def scene(key, *plates):
            return dict(sha256=key, plates=[dict(number=n) for n in plates])

        train = scene("train", "A", "B")
        val = scene("val", "B", "C")
        test = scene("test", "C", None)
        priority = reserve([("train", train), ("val", val), ("test", test)])
        self.assertEqual(exclusion(val, "val", priority), "reserved")
        self.assertEqual(exclusion(train, "train", priority), "reserved")
        self.assertEqual(exclusion(scene("test", "A"), "train", priority), "reserved")
        self.assertIsNone(exclusion(test, "test", priority))
        self.assertEqual(exclusion(dict(test, issues=["bad"]), "test", priority), "annotation")

    def test_crpd_direction_preserves_input(self):
        (plate,) = road_labels("1 1 1 10 30 10 30 1 2 京A12345".encode())
        original = plate["corners"]
        normalize_corners(plate, 32, 16)
        self.assertEqual(plate["corners"], [[1, 1], [30, 1], [30, 10], [1, 10]])
        self.assertEqual(plate["original_corners"], original)
        self.assertTrue(plate["double_row"])

    def test_archive_access_and_optional_supplements(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict("os.environ", clear=True):
            root = Path(folder).resolve()
            (root / "originals").mkdir()
            (root / "metadata").mkdir()
            (root / "metadata/release.json").write_text("{}")
            cfg = settings(root=root)
            self.assertEqual(set(cfg.tasks), {"detector", "recognition"})
            task = cfg.tasks["detector"]
            (task / "train").mkdir(parents=True)
            index = task / "train/labels.jsonl"
            with ZipFile(root / "originals" / ARCHIVES["crpd"], "w") as archive:
                archive.writestr("single/a.jpg", b"payload")
            row = dict(storage="originals", kind="scene", image="single/a.jpg", source="crpd", plates=[])
            index.write_text(json.dumps(row))
            path, _ = next(records(task, "train"))
            self.assertEqual(path.read_bytes(), b"payload")
            for invalid in (
                dict(image="../a.jpg"),
                dict(image="/a.jpg"),
                dict(source="unknown"),
                dict(storage="other"),
                dict(kind="crop"),
            ):
                index.write_text(json.dumps(row | invalid))
                with self.assertRaises(ValueError):
                    next(records(task, "train"))

    def test_cap_is_reproducible_and_counts_plates(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "train").mkdir()
            row = dict(image="file.jpg", plates=[dict(number=p) for p in ["皖A12345"] * 8 + ["京B12345"]])
            (root / "train/labels.jsonl").write_text(json.dumps(row))
            selected, counts = select_prefixes(root, 3, 123)
            self.assertEqual(counts, {"皖": 3, "京": 1})
            self.assertIn(8, selected)
            self.assertEqual(len(selected), 4)
            self.assertEqual(select_prefixes(root, 3, 123)[0], selected)

    def test_benchmark_does_not_shrink_denominator(self):
        quad = [[0, 0], [30, 0], [30, 10], [0, 10]]
        row = dict(
            source="crpd",
            width=32,
            height=16,
            issues=["missing"],
            plates=[
                dict(number="京A12345", corners=quad),
                dict(number=None),
                dict(number="京B12345", corners=quad[::-1]),
            ],
        )
        recognition = Mock(size=(160, 64), alphabet="#京AB12345")
        recognition.read.return_value = ("京A12345", "蓝", 0.7)
        counts = measure(row, np.zeros((16, 32, 3), dtype=np.uint8), recognition)
        self.assertEqual(counts["evaluated"], 1)
        self.assertEqual(counts["missing_number"], 1)
        self.assertEqual(counts["invalid_corners"], 1)
        self.assertEqual(metrics(counts)["exact_per_plate"], 1 / 3)
        self.assertEqual(metrics(counts)["additional_exact"], 2)
        self.assertEqual(metrics(dict(plates=200, exact=199))["additional_exact"], 0)
        self.assertEqual(metrics(dict(plates=201, exact=199))["additional_exact"], 1)

    def test_out_of_vocabulary_is_still_a_miss(self):
        row = dict(source="cblprd", plates=[dict(number="字A12345"), dict(number="京A12345")])
        recognition = Mock(size=(160, 64), alphabet="#京A123456")
        recognition.read.return_value = ("京A12346", "蓝", 0.7)
        counts = measure(row, np.zeros((16, 32, 3), dtype=np.uint8), recognition)
        self.assertEqual((counts["plates"], counts["evaluated"], counts["exact"]), (2, 2, 0))
        self.assertEqual((counts["outside_vocabulary"], counts["wrong_single"]), (1, 1))

    def test_cblprd_crops_preserve_missing_labels_in_denominator(self):
        image = np.zeros((50, 120, 3), dtype=np.uint8)
        labels = ["京A11223", "苏A11111", "鲁AD12345"]
        row = dict(source="cblprd", plates=[dict(number=n) for n in labels] + [dict(number=None)])
        counts, valid = targets(row, image)
        self.assertEqual((counts["plates"], counts["missing_number"]), (4, 1))
        self.assertEqual(valid, [(number, None) for number in labels])

    def test_reference_reads_double_rows_once_per_protocol(self):
        from training.evaluation import REVIEW, excluded, review
        from training.evaluation.metrics import PrefixMetrics

        audit = json.loads(REVIEW.read_bytes())
        rows = review("crpd", dict(index_sha256=audit["index_sha256"], split="test"))
        self.assertEqual(len(rows), 34)
        self.assertFalse(review("crpd", dict(index_sha256="other", split="test")))
        r = audit["unresolved"][0]
        sample = dict(member=r["member"], sha256=r["sha256"], plates=[dict(number=r["original"])] * 2)
        self.assertTrue(excluded(sample, r["plate_index"], rows))
        with self.assertRaises(ValueError):
            excluded(dict(sample, sha256="other"), r["plate_index"], rows)
        im = np.zeros((32, 100, 3), np.uint8)
        model = Mock(recognizer="cnn_ctc_ref", size=(100, 32), alphabet="#京A12345")
        model.read.side_effect = lambda image, double_row=False: (
            "京A12345" if double_row else "京A1234",
            None,
            0,
        )
        row = dict(source="cblprd", plates=[dict(number="京A12345", double_row=True)])
        meter = PrefixMetrics()
        stats = metrics(measure(row, im, model, provinces=meter))
        self.assertEqual((stats["exact"], stats["raw_crop"]["exact"], model.read.call_count), (1, 0, 2))
        self.assertEqual(meter.report()["prefix_macro_accuracy"], 1)
        self.assertEqual(measure(row, im, model, layout="raw")["exact"], 0)
        model.recognizer = "spatial_attention"
        model.read.reset_mock()
        measure(row, im, model)
        self.assertEqual(model.read.call_count, 1)
