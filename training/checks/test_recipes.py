"""Deterministic sampling, protected holdouts and the OCR training paths."""

import io
import json
import os
import tempfile
import unittest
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
from training.pipeline import prepare_recognition_data
from training.recognition import INPUTS
from training.recognition.augmentation import Augmenter, enabled
from training.sampling.recipe import load_recipe, preset_names
from training.sampling.sampler import epoch_order, prepare, preview
from training.sampling.samples import training_samples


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
            '[dataset]\ntask="recognition"\nseed=23\n[sampling]\nstrategy="natural"\nsamples_per_epoch=6\n'
        )

    def options(self, *args):
        return ["--recipe", str(self.file), "--data", str(self.data), *args]

    def test_upstream_visits_the_real_manifest_once(self):
        args = parse_args(["sample", "--ctc-upstream", *self.options()])
        meta = preview(args)
        self.assertEqual(meta["samples_per_epoch"], meta["real"])
        self.assertEqual(meta["epochs"][0]["extra"], 0)
        self.assertEqual(meta["synthetic"], 0)

    def supplement(self, budget=6):
        path = Path(load_recipe("balanced")["path"])
        self.file.write_text(
            path.read_text()
            .replace('sources = ["ccpd2019", "ccpd2020", "crpd"]', "")
            .replace("262144", str(budget))
            .replace("131072", str(budget // 2))
        )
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
        self.assertEqual(preset_names(), ["balanced", "baseline"])
        with self.assertRaisesRegex(ValueError, "balanced, baseline"):
            load_recipe("unknown")
        for name in preset_names():
            parsed = parse_args([*cmd, "--recipe", name])
            self.assertEqual(parsed.recipe["sampling"]["samples_per_epoch"], 262144)
            self.assertEqual(parsed.target, "recognition")
            self.assertEqual(bool(parsed.cblprd), name == "balanced")
        balanced = load_recipe("balanced")
        self.assertEqual(load_recipe("baseline")["dataset"], balanced["dataset"])
        self.assertEqual(balanced["synthetic"]["samples_per_epoch"], 131072)
        with self.assertRaises(ValueError):
            load_recipe("synthetic")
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
                parse_args([*cmd, "--recipe", "baseline", *options])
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

    def test_removed_options_do_not_silently_change_the_run(self):
        natural = self.file.read_text()
        for old in (
            natural.split("[sampling]")[0],
            natural.replace("natural", "province_balanced"),
            natural + "max_province_share=0.3",
            natural + "max_extra_per_number=8",
            natural + '[hard_examples]\nrecognizer="cnn_ctc"\nweight=5',
            natural + '[special]\ncharacters="警"',
            natural + "[scene]\nfraction=0.5",
            natural + '[synthetic]\nsource="cblprd"\nsamples_per_epoch=2',
        ):
            with self.subTest(old=old), self.assertRaises(ValueError):
                self.file.write_text(old)
                load_recipe(str(self.file))

    def test_baseline_covers_all_real_plates_before_repeats(self):
        path = Path(load_recipe("baseline")["path"])
        self.file.write_text(
            path.read_text().replace('sources = ["ccpd2019", "ccpd2020", "crpd"]', "").replace("262144", "9")
        )
        work = self.root / "plan"
        work.mkdir()
        args = parse_args(["sample", *self.options()])
        info = prepare(args, args.data, work, [1])
        order = np.load(work / "sampling/1.npy")
        self.assertEqual((len(order), set(order)), (9, {0, 1, 2}))
        self.assertEqual(info["extra"], 6)

    def test_balanced_pool_and_quota_are_independent(self):
        self.supplement(budget=32)
        work = self.root / "plan"
        work.mkdir()
        opts = ["sample", *self.options("--cblprd", str(self.extra))]
        args = parse_args(opts)
        info = prepare(args, args.data, work, range(1, 16))
        self.assertEqual(info["synthetic_prefixes"], {"宁": 1, "云": 1})
        self.assertEqual((info["real"], info["synthetic"]), (3, 2))
        (work / "run.json").write_text(json.dumps(dict(sampling=info)))
        for epoch, stage, dims in [(1, 1, 1), (10, 1, 1), (11, 2, 2), (12, 2, 2), (13, 2, 1), (15, 2, 1)]:
            order = epoch_order(work, epoch, 5)
            self.assertEqual((info["epochs"][epoch - 1]["stage"], order.ndim), (stage, dims))
            self.assertEqual(sum(order.reshape(32, -1)[:, 0] >= 3), 16)
        self.assertEqual(preview(parse_args([*opts, "--epoch", "11"]))["epochs"][0], info["epochs"][10])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args([*opts, "--epoch", "16"])
        self.file.write_text(
            self.file.read_text().replace("samples_per_epoch = 16", "samples_per_epoch = 12")
        )
        with self.assertRaisesRegex(ValueError, "50%"):
            load_recipe(str(self.file))

    def test_three_model_preflights_reproduce_preview(self):
        self.supplement(budget=32)
        options = self.options("--cblprd", str(self.extra))
        expected = preview(parse_args(["sample", *options, "--epoch", "11"]))
        for model in INPUTS:
            with self.subTest(model=model):
                args = parse_args(["train", "--recognizer", model, "--run", model, *options])
                work = self.root / model
                work.mkdir()
                report = prepare_recognition_data(args, work)
                self.assertEqual(report["sampling"]["epochs"][10], expected["epochs"][0])
                self.assertEqual(report["sampling"]["isolation"], expected["isolation"])
                (work / "run.json").write_text(json.dumps(report))
                rows = list(training_samples(args, work))
                self.assertEqual(len(rows), 5)
                self.assertEqual(epoch_order(work, 11, len(rows)).shape, (32, 2))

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
            self.assertTrue(set(order) <= set(range(5)))
            self.assertEqual(sum(order >= 3), 3)
        (work / "sampling/1.npy").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            epoch_order(work, 1, 5)
        (self.extra / "train.txt").write_text("c.png 桂A00002 普通蓝牌\n")
        with self.assertRaisesRegex(ValueError, "No disjoint"):
            preview(args)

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
                "[blur]\nprobability=1\n[lighting]\nprobability=1\n"
                "[deformation]\nsegments=8\nhorizontal=0.2\nvertical=0.045\n"
                "[jitter]\nprobability=1\nshift_pixels=2\ncorner_pixels=1\n"
            )
        return self.options()

    def test_trainers_with_online_augmentation(self):
        opts = self.augmented_recipe()
        with self.file.open("a") as f:
            f.write("[photometric]\nprobability=1\n[noise_sharpen]\nprobability=1\n")
        self.check_trainers(opts)

    def test_joint_sampling_pools(self):
        from types import SimpleNamespace

        from training.sampling.joint import joint_weights

        blue, green = SimpleNamespace(color="蓝"), SimpleNamespace(color="绿")
        w = joint_weights(["粤A", "粤B", "鄂A", "粤C", "粤D"], [blue, blue, blue, green, blue], 4, 0.35)
        self.assertTrue(w[2] == w[3] == w[4] > w[0])

    def test_colour_mask_replays_without_mutating_training_labels(self):
        config = dict(photometric=dict(probability=0.45), noise_sharpen=dict(probability=0.15))
        frames = np.full((24, 48, 168, 3), 42, dtype=np.uint8)
        ids = np.arange(len(frames))
        aug = Augmenter(config, 3912, 1)
        aug(frames.copy(), ids, np.ones(len(ids)))
        resumed = Augmenter(config, 3912, 1, aug.state())
        ca = np.ones(len(ids))
        cb = ca.copy()
        np.testing.assert_array_equal(aug(frames.copy(), ids, ca), resumed(frames.copy(), ids, cb))
        np.testing.assert_array_equal(ca, cb)
        self.assertEqual(set(ca), {-1, 1})

    def test_full_network_interrupt_and_resume(self):
        import torch

        from training.data.commands import check_data
        from training.pipeline import run_pipeline
        from training.recognition import checkpoint
        from training.recognition.networks import RECOGNITION_MODELS

        self.augmented_recipe()
        with self.file.open("a") as stream:
            stream.write("[photometric]\nprobability=0.45\n[noise_sharpen]\nprobability=0.15\n")
        for key in ("cnn_ctc", "clearlpr"):
            with self.subTest(key=key), redirect_stdout(io.StringIO()):

                def run(name, restart=False, *extra):
                    args = parse_args(
                        [
                            "train",
                            "--run",
                            name,
                            "--recognizer",
                            key,
                            "--device",
                            "cpu",
                            "--recognition-epochs",
                            "1",
                            "--recognition-batch",
                            "3",
                            "--prefer-earlier",
                            *self.options(),
                            *(["--full-network"] if key == "clearlpr" else []),
                            *extra,
                        ]
                    )
                    run_pipeline(args, check_data(args), output=self.root / key, restart=restart)

                save = checkpoint.save

                def interrupt(*args):
                    save(*args)
                    raise InterruptedError

                with patch.object(checkpoint, "INTERVAL", 1), patch.object(checkpoint, "save", interrupt):
                    with self.assertRaises(InterruptedError):
                        run("trial")
                with self.assertRaisesRegex(ValueError, "Cannot restart"):
                    run("trial", True, "--seed", "34")
                run("trial", True)
                run("control")

                def load(name):
                    path = self.root / key / name / "recognition/last.pt"
                    return torch.load(path, map_location="cpu", weights_only=True)["model"]

                state = load("trial")
                torch.testing.assert_close(state, load("control"), rtol=0, atol=0)
                from training.recognition import INITIAL_WEIGHTS

                initial = RECOGNITION_MODELS[key].restore(INITIAL_WEIGHTS[key]).state_dict()
                self.assertTrue(
                    any(
                        not torch.equal(state[k], v)
                        for k, v in initial.items()
                        if k.startswith("trunk.") and k.endswith(".weight")
                    )
                )
                self.assertTrue((self.root / key / "trial/models" / f"recog_{key}.onnx").exists())

    def test_shared_recipe_with_online_augmentation(self):
        opts = self.augmented_recipe()
        second = preview(parse_args(["sample", *opts, "--epoch", "2"]))
        plan = prepare(parse_args(["sample", *opts]), self.data, self.root, [1, 2])
        self.assertEqual(second["epochs"], plan["epochs"][1:])
        self.assertEqual(second["epochs"][0]["draws"], 6)

    def test_augmentation_replays_from_checkpoint_without_changing_order(self):
        before = preview(parse_args(["sample", *self.options()]))
        args = parse_args(["sample", *self.augmented_recipe()])
        self.assertEqual(preview(args)["epochs"], before["epochs"])
        self.assertTrue(enabled(args.recipe))
        for name in ("baseline", "balanced"):
            self.assertFalse(enabled(load_recipe(name)))
        rng = np.random.default_rng(42)
        images = rng.integers(0, 256, (6, 48, 168, 3), dtype=np.uint8)
        ids = np.arange(len(images))
        augment = Augmenter(args.recipe, args.seed, 1)
        augment(images[:3].copy(), ids[:3])
        state = augment.state()
        remaining = augment(images[3:].copy(), ids[3:])
        resumed = Augmenter(args.recipe, args.seed, 1, state)
        np.testing.assert_array_equal(remaining, resumed(images[3:].copy(), ids[3:]))
        self.assertFalse(np.array_equal(remaining, images[3:]))

    def check_trainers(self, opts):
        with redirect_stdout(io.StringIO()) as log:
            main(["sample", "--recognition-epochs", "1", *opts])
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
