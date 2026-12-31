"""Colour head selection and OCR invariance."""

import json
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from training import COLORS
from training.cli import parse_args
from training.color.train import fit, score, train
from training.data.paths import settings
from training.recognition import CHECKPOINT_FILES, CLEARLPR_WEIGHTS, INITIAL_WEIGHTS, INPUTS
from training.recognition.clearlpr.net import ClearLPR
from training.recognition.networks import RECOGNITION_MODELS


class ColorHeadTests(unittest.TestCase):
    @patch.dict("os.environ", clear=True)
    def test_options(self):
        root = self.enterContext(TemporaryDirectory())
        base = ["train", "--run", "smoke", "--root", root]
        folder = settings(root=root).tasks["color"]
        self.assertIsNone(parse_args(base).color)
        self.assertEqual(parse_args(base + ["--color"]).color, folder)
        self.assertEqual(parse_args(base + ["--target", "recognition", "--color-only"]).color, folder)
        self.assertEqual(parse_args(base + ["--color", str(folder)]).color, folder)
        for options in (
            ["--color", "--target", "detector"],
            ["--color-only"],
            ["--target", "recognition", "--color-only", "--cblprd"],
        ):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args(base + options)

    def test_ocr_frozen_and_best_epoch_restored(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(12)
            net = ClearLPR.restore(CLEARLPR_WEIGHTS).requires_grad_(False)
            x = torch.randn(5, 3, 64, 160)
            chars, _ = net(x)
            features = net.color.features(x, net.trunk(x))
            torch.testing.assert_close(features, net.extract(x)[1])
            data = features, torch.arange(len(COLORS))
            report = fit(net.color.requires_grad_(True), data, data, epochs=3, batch=5)
            selected = report["epochs"][report["selected"]]
            self.assertEqual(score(net.color, *data, report["selected"]), selected)
            self.assertEqual(selected["macro_recall"], max(r["macro_recall"] for r in report["epochs"]))
            torch.testing.assert_close(net(x)[0], chars, atol=0, rtol=0)

    @torch.no_grad()
    def test_merge_without_training(self):
        for key, cls in RECOGNITION_MODELS.items():
            with self.subTest(model=key), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                dest = folder / CHECKPOINT_FILES[key]
                net = cls.restore(INITIAL_WEIGHTS[key]) if key in INITIAL_WEIGHTS else cls().eval()
                net.save(dest)
                w, h = INPUTS[key].size
                sample = torch.randn(1, 3, h, w)
                text, color = net(sample)
                torch.testing.assert_close(net.forward_text(sample), text, atol=0, rtol=0)
                torch.testing.assert_close(net.color(net.color_features(sample)), color, atol=0, rtol=0)
                args = SimpleNamespace(
                    recognizer=key, color_only=False, recognition_device="cpu", ctc_upstream=key == "cnn_ctc",
                    color=folder, color_epochs=1, recognition_batch=2,
                )

                def fake_fit(head, *args, **kwargs):
                    self.assertTrue(all(p.requires_grad for p in head.parameters()))
                    next(head.parameters()).add_(0.01)
                    return dict(selected=0, epochs=[{}])

                crops = [(np.zeros((h, w, 3), dtype=np.uint8), 0)]
                with patch("training.color.train.crops", return_value=crops), patch(
                    "training.color.train.fit", side_effect=fake_fit
                ):
                    train(args, folder)
                merged = cls.restore(dest)
                torch.testing.assert_close(merged(sample)[0], text, atol=0, rtol=0)
                self.assertFalse(torch.equal(next(net.color.parameters()), next(merged.color.parameters())))
                self.assertTrue(json.loads((folder / "color.json").read_bytes())["ocr_unchanged"])
                torch.testing.assert_close(cls.restore(folder / "ocr.pt")(sample)[0], text, atol=0, rtol=0)

    @torch.no_grad()
    def test_transfer_profiles_and_training_only_heads(self):
        from training.formal import load_profile
        from training.recognition.clearlpr.auxiliary import AuxiliaryCTC
        from training.recognition.svtr.optimizer import transfer_optimizer

        args, _ = load_profile("clearlpr", "preview", Path("output"))
        self.assertTrue(args.color and args.full_network and args.clearlpr_aux_ctc)
        model = ClearLPR.restore(args.recognition_weights)
        numbers = ["皖A12345", "粤B12345"]
        aux = AuxiliaryCTC(args.recognition_weights, [SimpleNamespace(number=n) for n in numbers]).eval()
        images = torch.randn(2, 3, 64, 160)
        for single in ([], [0], [0, 1]):
            for adjusted in (True, False):
                loss = aux.loss(model, images, numbers, single, adjusted=adjusted)
                self.assertTrue(torch.isfinite(loss))
        self.assertFalse(any(k.startswith("aux_ctc") for k in model.state_dict()))
        with patch("pathlib.Path.is_file", return_value=True):
            args, _ = load_profile("svtr", "preview", Path("output"))
        self.assertTrue(args.color and args.svtr_upstream and not args.svtr_guidance)
        self.assertEqual(args.recognition_weights.name, "recog_svtr.pt")
        model = RECOGNITION_MODELS["svtr"]()
        opt, _ = transfer_optimizer(model, args.recognition_epochs)
        self.assertEqual(opt.defaults["lr"], 0.0003)
        trained = {id(p) for group in opt.param_groups for p in group["params"]}
        self.assertFalse(trained.intersection(map(id, model.color.parameters())))

    def test_formal_coverage_after_isolation(self):
        from training.data.color import check_coverage

        counts = dict.fromkeys(COLORS, 1)
        summary = {s: {"colors": counts} for s in ("train", "val")}
        check_coverage(None, summary, ())
        rows = [(None, {"sha256": "excluded", "plates": [{"color": COLORS[0]}]})]
        with patch("training.data.color.records", return_value=rows), self.assertRaisesRegex(ValueError, "train"):
            check_coverage(None, summary, {"excluded"})
        self.assertEqual(counts[COLORS[0]], 1)

    def test_missing_color_fails_before_sampling(self):
        from training.pipeline import prepare_recognition_data

        with TemporaryDirectory() as root:
            for key in INPUTS:
                args = SimpleNamespace(recognizer=key, color=Path(root))
                with self.assertRaisesRegex(FileNotFoundError, key):
                    prepare_recognition_data(args, Path(root))

    @torch.no_grad()
    def test_changed_backbone_rejects_merge(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            args = SimpleNamespace(
                recognizer="clearlpr", color_only=True, recognition_weights=CLEARLPR_WEIGHTS,
                recognition_device="cpu", ctc_upstream=False, color=folder, color_epochs=1,
                recognition_batch=2,
            )

            def corrupt(model, *args, **kwargs):
                self.assertFalse(model.training or any(p.requires_grad for p in model.trunk.parameters()))
                next(model.trunk.buffers()).add_(1)

            with patch("training.color.train.features", side_effect=corrupt), patch(
                "training.color.train.fit", return_value={}
            ), self.assertRaisesRegex(ValueError, "Frozen OCR"):
                train(args, folder)
            self.assertFalse(list(folder.iterdir()))
