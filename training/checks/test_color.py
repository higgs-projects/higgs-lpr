"""Colour head selection and OCR invariance."""

import unittest
from contextlib import redirect_stderr
from io import StringIO
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from training import COLORS
from training.cli import parse_args
from training.data.paths import settings
from training.recognition import CLEARLPR_WEIGHTS
from training.recognition.clearlpr.net import ClearLPR
from training.recognition.color import fit, score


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
