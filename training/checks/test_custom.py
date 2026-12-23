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
from zipfile import ZipFile

import cv2
import numpy as np

from training import file_sha256
from training.__main__ import main
from training.benchmark import measure
from training.checks.test_tasks import add_image, fixtures
from training.cli import parse_args
from training.data.library import ARCHIVES
from training.data.manifest import number_id, record
from training.data.paths import settings
from training.data.tasks import check_tasks
from training.recipes.metrics import ProvinceMetrics
from training.recipes.sampling import plan_orders, prepare, preview
from training.recognition import INPUTS
from training.recognition.samples import training_samples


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
            '[dataset]\ntask="recognition"\nsources=["crpd","custom"]\n'
            '[sampling]\nstrategy="province_balanced"\nsamples_per_epoch=8\n'
            "max_extra_per_number=3\nmax_province_share=0.5\n"
        )
        self.options = ["--recipe", str(self.recipe)]

    def drop(self, name, value):
        path = self.train / name
        self.assertTrue(cv2.imwrite(str(path), np.full((40, 120, 3), value, np.uint8)))
        return path

    def test_saved_membership_survives_new_loose_images_and_batches(self):
        from training.artifacts import read, write_json
        from training.recipes.cohort import rebuild

        self.drop("桂A12345.png", 8)
        args = parse_args(["train", "--run", "unit", *self.options])
        run = self.root / "first"
        run.mkdir()
        info = prepare(args, self.data, run, [1])
        version = read(run / "dataset/version.json")
        write_json(run / "run.json", dict(sampling=info, custom_version=version["sha256"]))
        self.drop("苏B12345.png", 9)
        batch = self.custom / "batches/first/macos/train"
        batch.mkdir(parents=True)
        path = batch / "local.png"
        cv2.imwrite(str(path), np.full((40, 120, 3), 11, np.uint8))
        row = record(
            path.name,
            file_sha256(path),
            120,
            40,
            [dict(number="云A12345", color="蓝", corners=None)],
            split="train",
            source="custom",
            kind="crop",
        )
        (batch / "labels.jsonl").write_text(json.dumps(row))
        replay = parse_args(["train", "--run", "replay", *self.options])
        self.assertEqual(rebuild(replay, run), info)
        pinned = parse_args(["sample", *self.options, "--custom-from", "first"], output=self.root)
        self.assertEqual(preview(pinned), info)
        self.assertEqual([item.number for item in replay._source_samples], ["桂A12345"])
        self.assertEqual(replay._source_samples[0].read((160, 64)).shape, (64, 160, 3))
        self.assertEqual(preview(parse_args(["sample", *self.options]))["custom"]["images"], 3)
        (run / "dataset/custom/train/labels.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "version changed"):
            rebuild(replay, run)

    def test_replay_excludes_local_imports_and_loose_crops(self):
        from experiments.inference.ablation import blocked

        self.drop("桂A12345.png", 8)
        for source in ("glpd", "clpr"):
            path = self.root / f"datasets/{source}/index.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        for index, source in enumerate(("macos", "mobile", "batches/abc/macos", "batches/.partial/mobile")):
            folder = self.custom / source / "train"
            folder.mkdir(parents=True)
            (folder / "labels.jsonl").write_text(
                json.dumps(dict(sha256=str(index) * 64, plates=[dict(number=f"川A1234{index}")]))
            )
        hashes, numbers = blocked(self.root)
        self.assertTrue({"桂A12345", "川A12340", "川A12341", "川A12342"} <= numbers)
        self.assertNotIn("川A12343", numbers)
        self.assertIn("2" * 64, hashes)

    def test_discovery_exclusions_and_pixel_integrity(self):
        self.drop("桂A12345.png", 8)
        self.drop("桂A12345_02.jpg", 9)
        self.drop("京A11222.png", 11)  # main test number
        self.drop("云A12345.png", 12)
        (self.train / "宁A12345.png").write_bytes((self.data / "val/original.png").read_bytes())
        holdout = self.custom / "city/test"
        holdout.mkdir(parents=True)
        row = record(
            "other.png", "a" * 64, 64, 24, [dict(number="云A12345")], split="test", source="city", kind="crop"
        )
        (holdout / "labels.jsonl").write_text(json.dumps(row))
        self.drop("青A12345.png", 13)
        color = self.custom / "color/val"
        color.mkdir(parents=True)
        row = dict(
            row, kind="color", split="val", plates=[dict(number=None, number_sha256=number_id("青A12345"))]
        )
        (color / "labels.jsonl").write_text(json.dumps(row))
        before = file_sha256(self.data / "train/labels.jsonl")
        args = parse_args(["sample", *self.options])
        first = preview(args)
        self.assertEqual(first["custom"]["prefixes"], {"桂": 1})
        self.assertEqual(first["custom"]["excluded"], {"reserved": 4, "same_number": 1})
        image = self.drop("琼B12345.jpg", 40)
        result = preview(args)
        self.assertEqual(result["custom"]["images"], 2)
        self.assertEqual(result["real"], 5)
        self.assertNotEqual(first["custom"]["sha256"], result["custom"]["sha256"])
        self.assertEqual(before, file_sha256(self.data / "train/labels.jsonl"))
        args = parse_args(["train", "--run", "unit", *self.options])
        run = self.root / "plan"
        run.mkdir()
        info = prepare(args, self.data, run, [1])
        self.assertEqual(info, result)
        (run / "run.json").write_text(json.dumps(dict(sampling=info)))
        args.data = self.data
        pool = list(training_samples(args, run))
        self.assertEqual([s.color for s in pool[-2:]], [-1, -1])
        image.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            pool[-1].read((160, 64))
        self.assertFalse((self.root / "manifests/supplements").exists())

    def test_local_scene_and_labeled_crop_use_original_pixels(self):
        raw = cv2.imencode(".png", np.full((52, 124, 3), 105, np.uint8))[1].tobytes()
        name = "scene/train/images/plate.png"
        plate = dict(
            number="宁A87654", color="蓝", double_row=False, corners=[[5, 4], [115, 6], [116, 43], [5, 44]]
        )
        row = record(name, hashlib.sha256(raw).hexdigest(), 124, 52, [plate], split="train", source="custom")
        row["origin_split"] = row.pop("split")
        (self.custom / name).parent.mkdir(parents=True)
        (self.custom / name).write_bytes(raw)
        (self.custom / "index.jsonl").write_text(json.dumps(row))
        raw = cv2.imencode(".png", np.full((30, 80, 3), 80, np.uint8))[1].tobytes()
        plate = dict(number="新B12345", color=None, corners=None)
        crop = record(
            "x.png",
            hashlib.sha256(raw).hexdigest(),
            80,
            30,
            [plate],
            split="train",
            source="local",
            kind="crop",
        )
        add_image(self.custom / "city/train", raw, crop)
        args = parse_args(["train", "--run", "unit", *self.options, "--color"])
        run = self.root / "plan"
        run.mkdir()
        result = prepare(args, self.data, run, [1])
        self.assertEqual(result["custom"]["kinds"], {"crop": 1, "scene": 1})
        self.assertEqual(args._source_samples[0].color, -1)
        scene = args._source_samples[1]
        self.assertEqual(scene.corners, row["plates"][0]["corners"])
        self.assertEqual(scene.read((256, 64)).shape, (64, 256, 3))
        self.assertGreaterEqual(scene.color, 0)

    def test_default_recipe_ignores_custom_and_invalid_files_are_reported(self):
        self.drop("unlabeled.jpg", 1)
        with self.assertRaisesRegex(ValueError, "NUMBER_view"):
            preview(parse_args(["sample", *self.options]))
        self.recipe.write_text(
            self.recipe.read_text()
            .replace(',"custom"', "")
            .replace("max_province_share=0.5", "max_province_share=1")
        )
        info = preview(parse_args(["sample", *self.options]))
        self.assertNotIn("custom", info)

    def test_external_holdout_and_parent_hash_are_reserved(self):
        self.drop("青A12345.jpg", 11)
        self.drop("桂A12345.png", 12)
        with ZipFile(self.root / "originals" / ARCHIVES["crpd"]) as archive:
            (self.train / "鲁A12345.jpg").write_bytes(archive.read("single/B2.jpg"))
        metadata = self.root / "metadata"
        metadata.mkdir()
        (metadata / "release.json").write_text(json.dumps(dict(benchmarks=dict(clpd={}))))
        row = dict(sha256="a" * 64, plates=[dict(number="青A12345")])
        with (
            patch("training.recipes.sampling.ARCHIVES", ["clpd"]),
            patch("training.recipes.sampling.held_out_rows", return_value=[row]),
        ):
            info = preview(parse_args(["sample", *self.options]))
        self.assertEqual(info["custom"]["prefixes"], {"桂": 1})
        self.assertEqual(info["custom"]["excluded"], {"reserved": 2})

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
        self.assertIn("custom", preview(parse_args(["sample", *self.options]))["sources"])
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
        path = test / "京A11220.png"
        self.assertTrue(cv2.imwrite(str(path), np.full((30, 80, 3), 45, np.uint8)))
        (test / "京A11220_02.png").write_bytes(path.read_bytes())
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
            alphabet="苏京A11220",
            recognizer="stub",
            path=path,
            read=lambda _: ("京A11220", None, 1),
        )
        with patch("training.benchmark.RecognitionModel", return_value=model):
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
            scene.update(origin_split="train", ocr_role="diagnostic")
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
        self.assertEqual(protocol["ocr_roles"], {"test": 1, "negative": 1, "diagnostic": 2})
        model = SimpleNamespace(
            size=(160, 64),
            alphabet="桂粤A12345",
            recognizer="stub",
            path=test / "粤A12345.png",
            read=lambda _: ("桂A12345", None, 1),
        )
        with patch("training.benchmark.RecognitionModel", return_value=model):
            independent = benchmark(self.root, "custom")
            report = benchmark(self.root, "custom", diagnostic=True)
        self.assertEqual(independent["total"]["plates"], 1)
        self.assertEqual(independent["total"]["exact"], 0)
        self.assertEqual(report["split"], "diagnostic")
        self.assertEqual(report["total"]["plates"], 2)
        self.assertEqual(report["total"]["exact"], 2)

    def test_loose_test_is_reserved_in_frozen_and_plain_training(self):
        from training.detector.train import dataset
        from training.pipeline import prepare_recognition_data, protect_custom_tests
        from training.recipes.samples import select_prefixes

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
        self.assertEqual(info["custom"]["prefixes"], {"冀": 1})
        self.assertEqual(info["isolation"]["excluded_main_numbers"], 1)
        self.assertEqual(len((run / "dataset/custom/test/labels.jsonl").read_text().splitlines()), 3)
        self.recipe.write_text(
            self.recipe.read_text()
            .replace(',"custom"', "")
            .replace("samples_per_epoch=8", "samples_per_epoch=2")
            .replace("max_province_share=0.5", "max_province_share=1")
        )
        self.assertEqual(
            preview(parse_args(["sample", *self.options]))["isolation"]["excluded_main_numbers"], 1
        )
        plain = parse_args(["train", "--run", "plain", "--target", "both"])
        protect_custom_tests(plain, {})
        prepare_recognition_data(plain, run)
        self.assertEqual(plain._main_selection, {1, 2})
        self.assertEqual(select_prefixes(self.data, 10, 12, plain._main_selection)[0], {1, 2})
        dataset(plain.tasks["detector"], self.root / "pose", holdout=plain._test_holdout)
        self.assertEqual(len(list((self.root / "pose/labels/train").iterdir())), 1)
