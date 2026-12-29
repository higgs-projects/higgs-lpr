"""Custom OCR data stays outside the published splits and all four trainers share the same pool."""

import hashlib
import io
import json
import os
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from training import file_sha256
from training.__main__ import main
from training.benchmark import measure
from training.checks.test_tasks import add_image, fixtures
from training.cli import parse_args
from training.data.manifest import record
from training.data.paths import settings
from training.data.tasks import check_tasks
from training.evaluation.metrics import ProvinceMetrics
from training.recognition import INPUTS
from training.sampling.sampler import plan_orders, prepare, preview


class CustomTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.enterContext(patch.dict(os.environ, {"PLATE_ROOT": str(self.root)}, clear=True))
        self.enterContext(patch("training.pipeline.OUTPUT", self.root / "output"))
        cfg = settings()
        fixtures(cfg)
        self.data = cfg.tasks["recognition"]
        self.custom = cfg.tasks["custom"]
        self.train = self.custom / "train"
        self.train.mkdir(parents=True)
        self.recipe = self.root / "recipe.toml"
        self.recipe.write_text(
            '[dataset]\ntask="recognition"\nsources=["crpd"]\n'
            '[sampling]\nstrategy="province_balanced"\nsamples_per_epoch=8\n'
            "max_extra_per_number=8\nmax_province_share=1\n"
        )
        self.options = ["--recipe", str(self.recipe)]

    def drop(self, name, value):
        path = self.train / name
        self.assertTrue(cv2.imwrite(str(path), np.full((40, 120, 3), value, np.uint8)))
        return path

    def test_custom_cannot_enter_training_or_validation(self):
        from training.data.manifest import records
        from training.sampling.recipe import load_recipe

        self.recipe.write_text(self.recipe.read_text().replace('["crpd"]', '["crpd", "custom"]'))
        for recipe in ("custom", str(self.recipe)):
            with self.assertRaisesRegex(ValueError, "test-only"):
                load_recipe(recipe)
        for split in ("train", "val"):
            path = self.data / split / "labels.jsonl"
            path.write_text(path.read_text().replace('"fixture"', '"custom"'))
            with self.assertRaisesRegex(ValueError, "test-only"):
                list(records(self.data, split))
            with self.assertRaises(SystemExit):
                parse_args(["train", "--run", "unit", f"--{split}-dir", str(self.custom / "test")])

    def register(self, model, tuning=None):
        import sys

        from training.data.custom_history import main as register

        values = [
            "audit",
            "--model",
            str(model),
            "--train",
            str(self.data / "train/labels.jsonl"),
            "--val",
            str(self.data / "val/labels.jsonl"),
        ]
        values += ["--tuning", str(tuning)] if tuning else ["--no-tuning"]
        with patch.object(sys, "argv", values), redirect_stdout(io.StringIO()):
            register()

    def test_rotation_capacity_and_synthetic_quota(self):
        numbers = ["皖" + str(i) for i in range(6)] + ["京1", "云1", "皖9"]
        recipe = dict(
            sampling=dict(
                strategy="province_balanced",
                samples_per_epoch=8,
                max_extra_per_number=2,
                max_province_share=0.5,
            )
        )
        args = (numbers, 8, Counter(皖=6, 京=1, 云=1), np.zeros(8, dtype=bool), recipe, 41)
        folder = self.root / "plans"
        stats = list(plan_orders(*args, [1, 2], folder))
        seen = set()
        for row in stats:
            order = np.load(folder / f"{row['epoch']}.npy")
            self.assertEqual(len(order), 8)
            self.assertEqual(row["prefixes"]["皖"], 4)
            self.assertEqual(Counter(order)[8], 1)
            self.assertLessEqual(max(Counter(order).values()), 3)
            seen.update(order)
        self.assertEqual(seen, set(range(9)))
        self.assertEqual(stats[1], next(plan_orders(*args, [2], self.root / "again")))
        recipe["sampling"]["samples_per_epoch"] = 5
        small = next(plan_orders(*args, [1], self.root / "small"))
        self.assertEqual(small["draws"], 5)
        recipe["sampling"]["max_province_share"] = 0.2
        with self.assertRaisesRegex(ValueError, "Infeasible"):
            next(plan_orders(*args, [1], self.root / "impossible"))

    def test_all_trainers_consume_exact_preview(self):
        data = check_tasks({"recognition": self.data}, published=False)
        (self.data / "metadata").mkdir()
        (self.data / "metadata/dataset.json").write_text(
            json.dumps(dict(task="recognition", splits=data["recognition"]))
        )
        self.drop("桂A12345.png", 70)
        self.drop("宁A12345.png", 80)
        result = preview(parse_args(["sample", *self.options]))
        for model in INPUTS:
            with self.subTest(model=model), redirect_stdout(io.StringIO()):
                main(
                    [
                        "train",
                        "--run",
                        model,
                        "--recognizer",
                        model,
                        "--recognition-epochs",
                        "1",
                        "--recognition-batch",
                        "4",
                        "--device",
                        "cpu",
                        *self.options,
                    ]
                )
                run = self.root / "output" / model
                info = json.loads((run / "run.json").read_bytes())
                self.assertEqual(info["sampling"], result)
                self.assertNotIn("_source_samples", info["args"])
                epoch = json.loads((run / "recognition/validation.json").read_bytes())["epochs"][0]
                self.assertEqual(epoch["trained"], 8)
                self.assertEqual(epoch["plates"], 3)

    def test_benchmark_preserves_invalid_corner_denominator(self):
        quad = [[1, 1], [30, 1], [30, 11], [1, 11]]
        row = dict(
            source="crpd",
            width=32,
            height=16,
            plates=[
                dict(number="京A12345", corners=quad),
                dict(number="桂A12345", corners=quad[::-1]),
                dict(number=None),
            ],
        )
        model = SimpleNamespace(size=(160, 64), alphabet="京桂A12345", read=lambda _: ("京A12345", None, 1))
        meter = ProvinceMetrics()
        counts = measure(row, np.zeros((16, 32, 3), np.uint8), model, provinces=meter)
        self.assertEqual(counts["plates"], 3)
        self.assertEqual(meter.report()["province_macro_accuracy"], 0.5)
        self.assertEqual(meter.report()["provinces"]["桂"]["plate_accuracy"], 0.0)

    def test_registry_with_only_custom_validates_version(self):
        release = self.custom / "dataset.json"
        release.write_text('{"source":"custom","version":3}')
        registry = self.root / "metadata/local.json"
        registry.parent.mkdir(exist_ok=True)
        registry.write_text(
            json.dumps(dict(version=3, custom=dict(path="datasets/custom", sha256=file_sha256(release))))
        )
        self.drop("桂A12345.png", 43)
        self.assertNotIn("custom", preview(parse_args(["sample", *self.options]))["sources"])
        release.write_text("{}")
        with self.assertRaisesRegex(ValueError, "Changed local release: custom"):
            preview(parse_args(["sample", *self.options]))

    def test_custom_test_report_excludes_training_partial_and_duplicate_images(self):
        from training.benchmark import benchmark
        from training.data.commands import check_data

        args = parse_args(["check", "--source", "custom"])
        self.assertEqual(check_data(args)["plates"], 0)
        with self.assertRaisesRegex(ValueError, "No labelled"):
            benchmark(self.root, "custom")
        self.drop("桂A12345.png", 120)
        test = self.custom / "test"
        test.mkdir()
        path = test / "京A11229.png"
        self.assertTrue(cv2.imwrite(str(path), np.full((30, 80, 3), 45, np.uint8)))
        (test / "京A11229_02.png").write_bytes(path.read_bytes())
        raw = cv2.imencode(".png", np.full((40, 120, 3), 95, np.uint8))[1].tobytes()
        quad = [[1, 1], [118, 1], [118, 38], [1, 38]]
        plate = dict(number="苏A11220", corners=quad, double_row=False, color="蓝")
        row = record(
            "scene.png", hashlib.sha256(raw).hexdigest(), 120, 40, [plate], split="test", source="custom"
        )
        row["origin_source"] = "mobile"
        add_image(self.custom / "batches/one/mobile/test", raw, row)
        add_image(self.custom / "batches/.partial/mobile/test", b"broken", row)
        protocol = check_data(args)
        self.assertEqual(protocol["groups"], {"mobile": 1, "custom": 1})
        self.assertEqual(protocol["duplicates"], 1)
        model = SimpleNamespace(
            size=(160, 64),
            alphabet="苏京A11229",
            recognizer="stub",
            path=path,
            read=lambda _: ("京A11229", None, 1),
        )
        with patch("training.benchmark.RecognitionModel", return_value=model):
            with self.assertRaisesRegex(ValueError, "No independent"):
                benchmark(self.root, "custom")
            self.register(path)
            result = benchmark(self.root, "custom", by_province=True)
        self.assertEqual(result["split"], "test")
        self.assertEqual(result["index_sha256"], protocol["index_sha256"])
        self.assertEqual(result["total"]["plates"], 2)
        self.assertEqual(result["total"]["exact_per_plate"], 0.5)
        self.assertEqual(result["subsets"]["mobile"]["exact"], 0)
        (test / "桂A11220.png").write_bytes(path.read_bytes())
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            check_data(args)

    def test_recovered_scenes_are_held_out_and_scored_separately(self):
        from training.benchmark import benchmark
        from training.data.custom import test_catalog
        from training.pipeline import protect_custom_tests

        scenes = self.custom / "scene/test"
        plate = dict(number="桂A12345", corners=[[2, 3], [76, 3], [76, 27], [2, 27]], double_row=False)
        for i, plates in enumerate(([plate], [])):
            raw = cv2.imencode(".png", np.full((30, 80, 3), i, np.uint8))[1].tobytes()
            scene = record(
                f"images/{i}.png",
                hashlib.sha256(raw).hexdigest(),
                80,
                30,
                plates,
                split="test",
                source="custom",
            )
            scene.update(origin_split="train", ocr_role="diagnostic", time_of_day="day")
            add_image(scenes, raw, scene)
        with self.assertRaisesRegex(ValueError, "No independent"):
            benchmark(self.root, "custom")
        args = SimpleNamespace(custom_tests=self.custom)
        protect_custom_tests(args, {})
        self.assertEqual(args._test_holdout[0], {"桂A12345"})
        self.assertEqual(len(args._test_holdout[1]), 2)
        test = self.custom / "test"
        test.mkdir()
        for i, number in enumerate(("桂A12345", "粤A12345"), 2):
            self.assertTrue(cv2.imwrite(str(test / f"{number}.png"), np.full((30, 80, 3), i, np.uint8)))
        protocol, _ = test_catalog(self.custom)
        self.assertEqual(protocol["ocr_roles"], {"unverified": 1, "negative": 1, "diagnostic": 2})
        model = SimpleNamespace(
            size=(160, 64),
            alphabet="桂粤A12345",
            recognizer="stub",
            path=test / "粤A12345.png",
            read=lambda _: ("桂A12345", None, 1),
        )
        with patch("training.benchmark.RecognitionModel", return_value=model):
            self.register(model.path)
            independent = benchmark(self.root, "custom")
            report = benchmark(self.root, "custom", diagnostic=True)
        self.assertEqual(independent["total"]["plates"], 1)
        self.assertEqual(independent["total"]["exact"], 0)
        self.assertEqual(report["split"], "diagnostic")
        self.assertEqual(report["total"]["plates"], 2)
        self.assertEqual(report["total"]["exact"], 2)
        self.assertEqual(report["time_of_day"]["day"]["plates"], 1)
        self.assertIsNone(report["time_of_day"]["day"]["meets_target"])
        self.assertIsNone(report["time_of_day"]["day"]["required_exact"])

    def test_loose_test_is_reserved_in_recipe_and_plain_training(self):
        from training.detector.train import dataset
        from training.pipeline import prepare_recognition_data, protect_custom_tests
        from training.sampling.samples import select_prefixes

        self.drop("桂A12345.png", 10)
        self.drop("粤A12345.png", 11)
        test = self.custom / "test"
        test.mkdir()
        for name, value in (("京A11220", 31), ("桂A12345", 32), ("苏A11220", 11)):
            self.assertTrue(cv2.imwrite(str(test / (name + ".png")), np.full((40, 120, 3), value, np.uint8)))
        self.drop("冀A12345.png", 12)
        args = parse_args(["train", "--run", "unit", *self.options])
        run = self.root / "first"
        run.mkdir()
        info = prepare(args, self.data, run, [1])
        self.assertNotIn("custom", info)
        self.assertEqual(info["isolation"]["excluded_main_numbers"], 1)
        plain = parse_args(["train", "--run", "plain", "--target", "both"])
        protect_custom_tests(plain, {})
        prepare_recognition_data(plain, run)
        self.assertEqual(plain._main_selection, {1, 2})
        self.assertEqual(select_prefixes(self.data, 10, 12, plain._main_selection)[0], {1, 2})
        dataset(plain.tasks["detector"], self.root / "pose", holdout=plain._test_holdout)
        self.assertEqual(len(list((self.root / "pose/labels/train").iterdir())), 1)

    def test_history_matches_image_parent_number_and_tuning_per_export(self):
        from training.data.custom import test_catalog
        from training.data.custom_history import path_for

        scenes = self.custom / "scene/test"
        periods = []
        for i, number in enumerate(("京A11220", "京B11221", "粤A12345", "桂A12345", "冀A12345")):
            raw = cv2.imencode(".png", np.full((30, 80, 3), i, np.uint8))[1].tobytes()
            row = record(
                f"images/{i}.png",
                hashlib.sha256(raw).hexdigest(),
                80,
                30,
                [dict(number=number, corners=[[2, 3], [76, 3], [76, 27], [2, 27]], double_row=False)],
                split="test",
                source="custom",
            )
            row.update(ocr_role="diagnostic", origin_split="train", overlap={"study": "old"})
            add_image(scenes, raw, row)
            periods.append(dict(sha256=row["sha256"], time_of_day="day" if i else "night"))
        (scenes / "time_of_day.jsonl").write_text("".join(json.dumps(r) + "\n" for r in periods))
        tune = self.root / "tuning.jsonl"
        tune.write_text(
            json.dumps(
                dict(sha256="a" * 64, scene_sha256=periods[2]["sha256"], plates=[dict(number="桂A12345")])
            )
        )
        self.register(tune, tune)
        model = file_sha256(tune)
        result, rows = test_catalog(self.custom, model=model, ocr_role="test")
        self.assertEqual(result["history"]["matches"], dict(train=1, val=1, tuning=2))
        self.assertEqual(result["time_of_day"], {"day": 1})
        self.assertEqual(rows[0]["plates"][0]["number"], "冀A12345")
        self.assertEqual(test_catalog(self.custom, model="b" * 64)[0]["ocr_roles"]["unverified"], 5)
        self.register(self.recipe)
        self.assertEqual(test_catalog(self.custom, model=file_sha256(self.recipe))[0]["ocr_roles"]["test"], 3)
        path = path_for(self.custom, model)
        history = json.loads(path.read_bytes())
        del history["val"]
        path.write_text(json.dumps(history))
        self.assertEqual(test_catalog(self.custom, model=model)[0]["ocr_roles"]["unverified"], 2)
        (self.custom / "test").mkdir()
        cv2.imwrite(str(self.custom / "test/津B12345.png"), np.ones((33, 80, 3), np.uint8))
        self.assertFalse(test_catalog(self.custom, model=file_sha256(self.recipe))[0]["history"]["current"])

    def test_history_propagates_across_sibling_plates_and_preserves_old_exposures(self):
        from training.data.custom_history import audit, inventory, matches, path_for, scope

        ids = ["a" * 64, "b" * 64, "c" * 64, "d" * 64]
        groups = [["桂A11111"], ["桂A11111", "京A12345"], ["京A12345"], ["沪B12345"]]
        rows = [
            dict(sha256=sha, plates=[dict(number=n) for n in group])
            for sha, group in zip(ids, groups, strict=True)
        ]
        model = "e" * 64
        subjects = inventory(rows)
        path = path_for(self.custom, model)
        path.parent.mkdir(parents=True)
        stage = matches(subjects, {ids[2]}, set(), evidence=["verified"], complete=True)
        empty = matches(subjects, set(), set(), evidence=["verified"], complete=True)
        path.write_text(
            json.dumps(
                dict(
                    version=1,
                    model_sha256=model,
                    scope_sha256=scope(subjects),
                    train=empty,
                    val=empty,
                    tuning=stage,
                )
            )
        )
        decisions, _ = audit(self.custom, rows, model, set())
        self.assertEqual(list(decisions.values()), ["diagnostic"] * 3 + ["test"])
        decisions, _ = audit(self.custom, rows[:3], model, set())
        self.assertEqual(list(decisions.values()), ["diagnostic"] * 3)

    def test_daylight_annotations_must_agree(self):
        from training.data.custom import test_catalog

        scenes = self.custom / "scene/test"
        raw = cv2.imencode(".png", np.zeros((30, 80, 3), np.uint8))[1].tobytes()
        sha = hashlib.sha256(raw).hexdigest()
        row = record("negative.png", sha, 80, 30, [], split="test", source="custom")
        add_image(scenes, raw, dict(row, time_of_day="night"))
        meta = scenes / "time_of_day.jsonl"
        meta.write_text(json.dumps(dict(sha256=sha, time_of_day="day")))
        with self.assertRaisesRegex(ValueError, "Conflicting time_of_day"):
            test_catalog(self.custom)
        meta.write_text(json.dumps(dict(sha256="c" * 64, time_of_day="unknown")))
        with self.assertRaisesRegex(ValueError, "Unknown image"):
            test_catalog(self.custom)
