"""Deterministic sampling, protected holdouts and the OCR training paths."""

import io
import json
import os
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from training import file_sha256
from training.__main__ import main
from training.checks.test_tasks import fixtures
from training.cli import parse_args
from training.data.paths import settings
from training.evaluation.metrics import ProvinceMetrics
from training.recognition import INPUTS
from training.sampling.province import repeats
from training.sampling.recipe import load_recipe
from training.sampling.sampler import epoch_order, prepare, preview


class RecipeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.enterContext(patch.dict(os.environ, {"PLATE_ROOT": str(self.root)}, clear=True))
        self.enterContext(patch("training.pipeline.OUTPUT", self.root / "output"))
        cfg = settings()
        fixtures(cfg)
        self.data = cfg.tasks["recognition"]
        self.extra = self.root / "extra"
        self.extra.mkdir()
        self.file = self.root / "custom.toml"
        self.file.write_text(
            '[dataset]\ntask="recognition"\nseed=23\n[sampling]\n'
            'strategy="province_balanced"\nsamples_per_epoch=6\nmax_extra_per_number=2\n'
        )

    def options(self, *args):
        return ["--recipe", str(self.file), "--data", str(self.data), *args]

    def supplement(self):
        with self.file.open("a") as f:
            f.write('[synthetic]\nsource="cblprd"\nsamples_per_epoch=2\n')
        (self.extra / "val.txt").write_text("v.png 桂A00000 普通蓝牌\n")
        (self.extra / "train.txt").write_text(
            "a.png 京A11222 普通蓝牌\nb.png 桂A00000 普通蓝牌\n"
            "v.png 桂A00001 普通蓝牌\nc.png 桂A00002 普通蓝牌\n"
            "d.png 宁A11111 普通蓝牌\ne.png 云A22222 双层黄牌\nf.png 宁A11111 普通蓝牌\n"
        )
        for i, key in enumerate("vdef"):
            cv2.imwrite(str(self.extra / f"{key}.png"), np.full((48, 128, 3), 20 + i, np.uint8))
        (self.extra / "c.png").write_bytes((self.data / "test/original.png").read_bytes())

    def test_defaults_and_invalid_combinations(self):
        cmd = ["train", "--run", "unit"]
        before = parse_args(cmd)
        self.assertEqual((before.recipe, before.seed, before.cblprd_per_type), (None, 3912, 200))
        for name in ("baseline", "balanced", "synthetic", "hard_examples"):
            parsed = parse_args([*cmd, "--recipe", name])
            self.assertEqual(parsed.recipe["sampling"]["samples_per_epoch"], 262144)
            self.assertEqual(parsed.target, "recognition")
            self.assertEqual(bool(parsed.cblprd), name in ("synthetic", "hard_examples"))
        both = parse_args([*cmd, "--recipe", "baseline", "--target", "both", "--parallel"])
        self.assertEqual(set(both.tasks), {"detector", "recognition"})
        for options in (
            ["--target", "detector"],
            ["--target", "recognition", "--color-only"],
            ["--recognition-prefix-cap", "2"],
            ["--cblprd-per-type", "3"],
            ["--cblprd"],
        ):
            with self.subTest(options=options), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args([*cmd, "--recipe", "balanced", *options])
        with self.file.open("a") as f:
            f.write("sample_per_epoch=2\n")
        with self.assertRaisesRegex(ValueError, "Unknown"):
            load_recipe(str(self.file))

    def test_determinism_and_source_filter(self):
        self.file.write_text(self.file.read_text().replace("seed=23", 'sources=["crpd"]\nseed=23'))
        args = parse_args(["sample", *self.options()])
        a = preview(args)
        self.assertEqual(a, preview(args))
        self.assertEqual((a["seed"], a["sources"], a["extra"]), (23, {"crpd": 2}, 4))
        self.assertNotEqual(
            a["epochs"], preview(parse_args(["sample", *self.options("--epoch", "2")]))["epochs"]
        )
        self.assertEqual(parse_args(["sample", *self.options("--seed", "0")]).seed, 0)
        self.assertFalse((self.root / "output").exists())
        self.file.write_text(self.file.read_text().replace("samples_per_epoch=6", "samples_per_epoch=1"))
        with self.assertRaisesRegex(ValueError, "include all"):
            preview(parse_args(["sample", *self.options()]))

    def test_number_cap_shared_by_many_views(self):
        ids = np.array([0, 0, 0, 1, 2])
        weights = np.array([100.0, 100.0, 100.0, 2.0, 1.0])
        rng = np.random.default_rng(842)
        draw = repeats(rng, ids, weights, 6, 2)
        self.assertEqual(Counter(ids[draw]), {0: 2, 1: 2, 2: 2})
        with self.assertRaisesRegex(ValueError, "capacity"):
            repeats(rng, ids, weights, 7, 2)

    def test_baseline_and_balanced_use_equal_budgets_and_all_images(self):
        for key in ("baseline", "balanced"):
            args = parse_args(["sample", "--recipe", key, "--data", str(self.data)])
            path = Path(args.recipe["path"])
            self.file.write_text(
                path.read_text()
                .replace('sources = ["ccpd2019", "ccpd2020", "crpd"]', '')
                .replace("262144", "9")
            )
            work = self.root / key
            work.mkdir()
            args = parse_args(["sample", *self.options()])
            info = prepare(args, args.data, work, [1])
            order = np.load(work / "sampling/1.npy")
            self.assertEqual((len(order), set(order)), (9, {0, 1, 2}))
            self.assertEqual(info["extra"], 6)

    def test_mixed_holdout_conflicts_fail_before_sampling(self):
        path = self.data / "val/labels.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["plates"][0]["number"] = "京A11220"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with self.assertRaisesRegex(ValueError, "number crosses"):
            preview(parse_args(["sample", *self.options()]))

    def test_no_synthetic_leak_or_silent_underfill(self):
        self.supplement()
        args = parse_args(["sample", *self.options("--cblprd", str(self.extra))])
        work = self.root / "plan"
        work.mkdir()
        info = prepare(args, args.data, work, [1, 2])
        self.assertEqual(info["synthetic_prefixes"], {"宁": 1, "云": 1})
        self.assertEqual(info["cblprd"]["counts"], {"普通蓝牌": 1, "双层黄牌": 1})
        (work / "run.json").write_text(json.dumps(dict(sampling=info)))
        for epoch in (1, 2):
            order = epoch_order(work, epoch, 5)
            self.assertEqual(set(order), set(range(5)))
            self.assertEqual(sum(order >= 3), 2)
        (work / "sampling/1.npy").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            epoch_order(work, 1, 5)
        (self.extra / "train.txt").write_text("c.png 桂A00002 普通蓝牌\n")
        with self.assertRaisesRegex(ValueError, "Not enough disjoint"):
            preview(args)

    def test_difficulty_uses_training_only(self):
        with self.file.open("a") as f:
            f.write('[hard_examples]\nrecognizer="clearlpr"\nweight=5\n')
        with patch("training.inference.RecognitionModel.read", return_value=("", None, 0)) as read:
            info = preview(parse_args(["sample", *self.options()]))
        self.assertEqual(read.call_count, 3)
        self.assertEqual(info["hard_plates"], 3)
        self.assertEqual(info["epochs"][0]["hard_draws"], 6)

    def test_hard_examples_use_the_reference_resolution(self):
        with self.file.open("a") as f:
            f.write('[hard_examples]\nrecognizer="cnn_ctc"\nweight=5\n')
        images = []
        for mode in ("scene", "crop"):
            args = parse_args(["sample", *self.options("--rectification", mode)])
            with patch("training.inference.RecognitionModel.read", return_value=("", None, 0)) as read:
                result = preview(args)
                images.append(read.call_args_list[0].args[0])
            self.assertEqual(result["rectification"], mode)
            self.assertEqual(images[-1].shape, (48, 168, 3))
        self.assertFalse(np.array_equal(*images))

    def test_metrics_separate_prefix_plate_and_unknown_color(self):
        meter = ProvinceMetrics()
        meter.update(["皖A", "皖B", "桂A", "使A"], ["皖A", "皖C", "皖A", "使A"], [True, False, False, True])
        report = meter.report(dict(plates=4, exact=2, color_labels=0, correct_color=0))
        self.assertEqual(report["province_macro_accuracy"], 0.25)
        self.assertEqual(report["province_accuracy"], 2 / 3)
        self.assertEqual(report["non_wan_accuracy"], 0)
        self.assertIsNone(report["color_accuracy"])

    def test_all_cpu_trainers_use_preview_order(self):
        self.supplement()
        self.check_trainers(self.options("--cblprd", str(self.extra)))

    def augmented_recipe(self):
        with self.file.open("a") as f:
            f.write(
                'max_province_share=1\n[scene]\nfraction=0.5\n[special]\ncharacters="A警"\n'
                "[deformation]\nsegments=8\nhorizontal=0.2\nvertical=0.045\n"
                "[jitter]\nprobability=1\nshift_pixels=2\ncorner_pixels=1\n"
            )
        return self.options()

    def test_trainers_with_online_augmentation(self):
        self.check_trainers(self.augmented_recipe())

    def test_shared_recipe_with_online_augmentation(self):
        opts = self.augmented_recipe()
        second = preview(parse_args(["sample", *opts, "--epoch", "2"]))
        plan = prepare(parse_args(["sample", *opts]), self.data, self.root, [1, 2])
        self.assertEqual(second["epochs"], plan["epochs"][1:])
        self.assertEqual(second["epochs"][0]["resampled"]["draws"], 6)
        self.assertIn("crpd", second["quality_thresholds"]["dark"])
        self.assertEqual(set(second["quality_thresholds"]["dark"]), set(second["sources"]))

    def check_trainers(self, opts):
        with redirect_stdout(io.StringIO()) as log:
            main(["sample", *opts])
        expected = json.loads(log.getvalue())
        for model in INPUTS:
            with self.subTest(model=model), redirect_stdout(io.StringIO()):
                main(
                    [
                        "train",
                        "--target",
                        "recognition",
                        "--recognizer",
                        model,
                        "--run",
                        model,
                        "--recognition-epochs",
                        "1",
                        "--recognition-batch",
                        "3",
                        "--device",
                        "cpu",
                        *opts,
                    ]
                )
                run = self.root / "output" / model
                report = json.loads((run / "run.json").read_bytes())
                self.assertEqual(report["sampling"], expected)
                self.assertEqual(report["rectification"]["mode"], "scene")
                self.assertEqual(report["rectification"]["size"], list(INPUTS[model].size))
                self.assertEqual(set(report["rectification"]["scene_manifests"]), {"train", "val", "test"})
                self.assertEqual(file_sha256(run / "recipe.toml"), report["args"]["recipe"]["sha256"])
                row = json.loads((run / "recognition/validation.json").read_bytes())["epochs"][0]
                self.assertEqual((row["trained"], row["plates"], row["provinces"]["京"]["plates"]), (6, 3, 3))
                self.assertTrue((run / "models" / f"recog_{model}.onnx").is_file())
