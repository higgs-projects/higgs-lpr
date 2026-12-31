"""CTC character alignment, weight provenance and end-to-end recognition training."""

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
import torch

from training import ALPHABET, MODELS, file_sha256
from training.__main__ import main
from training.bundle import CTC_REFERENCE_PATH
from training.checks.test_tasks import fixtures
from training.cli import parse_args
from training.data.paths import settings
from training.inference import RecognitionModel, session
from training.recognition import CNN_CTC_WEIGHTS, INPUTS
from training.recognition.cnn_ctc.net import CNNCTC, CNNCTCReference
from training.recognition.layers.ctc import ORIGINAL, SYMBOLS, decode, normalize, sequence_loss


class SequenceTests(unittest.TestCase):
    def test_upstream_profile_and_guards(self):
        from training.formal import load_profile

        args, _ = load_profile("cnn_ctc", "plan", Path("output"), device="cuda")
        self.assertEqual(args.recognition_weights, CNN_CTC_WEIGHTS)
        self.assertTrue(args.ctc_upstream and args.prefer_earlier and args.color)
        self.assertEqual(
            (args.recognition_epochs, args.recognition_batch, args.color_epochs), (100, 256, 120)
        )
        self.assertEqual(args.recipe["sampling"]["strategy"], "natural")
        self.assertFalse(args.cblprd)
        cmd = ["train", "--run", "unit", "--ctc-upstream"]
        for opts in (["--recognizer", "svtr"], ["--recognizer", "cnn_ctc", "--recipe", "balanced"]):
            with self.subTest(opts=opts), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(cmd + opts)

    @torch.no_grad()
    def test_upstream_flips_images_before_frozen_cnn(self):
        from training.color.train import features

        net = CNNCTC.restore(CNN_CTC_WEIGHTS)
        image = np.random.default_rng(42).integers(0, 256, (48, 168, 3), dtype=np.uint8)
        with patch("training.color.train.crops", return_value=[(image, 1)]):
            x, labels = features(net, None, "train", INPUTS["cnn_ctc"], flips=True)
        self.assertEqual(labels.tolist(), [1])
        for i, pixels in enumerate([image, image[:, ::-1]]):
            expected = net.trunk(torch.from_numpy(normalize(pixels)[None]))
            torch.testing.assert_close(x[:, i], expected)

    @torch.no_grad()
    def test_upstream_stages_without_training(self):
        from training.color.train import color_optimizer
        from training.recognition.train import upstream_ocr

        net = CNNCTC.restore(CNN_CTC_WEIGHTS).requires_grad_(True)
        optimizer, schedule = upstream_ocr(net, 0.001)
        self.assertIsInstance(optimizer, torch.optim.Adam)
        self.assertEqual(list(schedule.milestones), [60, 80])
        self.assertFalse(net.color.training or any(p.requires_grad for p in net.color.parameters()))
        x = torch.rand(2, 3, 48, 168)
        self.assertTrue(torch.equal(net.read_text(net.trunk(x)), net(x)[0]))
        net.eval().requires_grad_(False)
        optimizer, schedule = color_optimizer(net.color.requires_grad_(True), 120, True)
        self.assertIsInstance(optimizer, torch.optim.SGD)
        self.assertEqual(schedule.T_max, 120)
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.0025)
        self.assertFalse(any(p.requires_grad for p in net.trunk.parameters()))
        self.assertFalse(any(p.requires_grad for p in net.text.parameters()))

    def test_ctc_collapses_repeats_before_blanks(self):
        self.assertTrue(SYMBOLS.startswith(ORIGINAL))
        self.assertTrue(set(ALPHABET) <= set(SYMBOLS))
        self.assertEqual(len(set(SYMBOLS)), len(SYMBOLS))
        tokens = np.array([SYMBOLS.index(c) for c in "#京京AA#A#88#8#8#88#"])
        self.assertEqual(decode(tokens), "京AA8888")
        self.assertEqual(decode(np.zeros(21, dtype=int)), "")

    def test_variable_length_and_supplemental_labels(self):
        logits = torch.randn(2, 21, len(SYMBOLS), requires_grad=True)
        loss = sequence_loss(logits, ["京AIO12临", "粤BD88888"])
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue((logits.grad.abs().sum((1, 2)) > 0).all())
        with self.assertRaises(ValueError):
            sequence_loss(logits[:1], ["京A#1234"])

    @torch.no_grad()
    def test_pretrained_matches_original_onnx(self):
        model = CNNCTC.restore(CNN_CTC_WEIGHTS)
        original = session(MODELS / CTC_REFERENCE_PATH)
        bgr = np.random.default_rng(42).integers(0, 256, (48, 168, 3), dtype=np.uint8)
        x = normalize(bgr)[None]
        np.testing.assert_allclose(x[0, :, 0, 0], (bgr[0, 0] / 255 - 0.588) / 0.193, atol=1e-6)
        old, colors = original.run(None, {"image": x})
        ref = CNNCTCReference.restore(CNN_CTC_WEIGHTS)
        letters, paint = ref(torch.from_numpy(x))
        np.testing.assert_allclose(letters.numpy(), old, atol=3e-4)
        np.testing.assert_allclose(paint.numpy(), colors, atol=1e-4)
        logits, predicted = model(torch.from_numpy(x))
        np.testing.assert_allclose(logits.numpy()[:, :, : len(ORIGINAL)], old, atol=3e-4)
        np.testing.assert_array_equal(logits.argmax(-1).numpy(), old.argmax(-1))
        np.testing.assert_allclose(predicted.numpy(), colors, atol=1e-4)

    def test_cli_guards_model_specific_options(self):
        base = ["train", "--target", "recognition", "--run", "unit"]
        args = parse_args(base + ["--recognizer", "cnn_ctc", "--device", "mps"])
        self.assertEqual(args.recognition_device, "mps")
        self.assertIsNone(args.recognition_prefix_cap)
        self.assertEqual(parse_args(base).recognizer, "clearlpr")
        for options in (
            ["--ctc-scratch"],
            ["--recognizer", "cnn_ctc", "--recognition-width", "512"],
            ["--recognizer", "cnn_ctc", "--ctc-scratch", "--color-only"],
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(base + options)


class TrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.out = self.root / "output"
        for context in (
            patch.dict(os.environ, {"PLATE_ROOT": str(self.root)}, clear=True),
            patch("training.pipeline.OUTPUT", self.out),
            patch("training.__main__.OUTPUT", self.out),
        ):
            context.start()
            self.addCleanup(context.stop)
        self.paths = settings()
        fixtures(self.paths)
        self.data = str(self.paths.tasks["recognition"])

    def train(self, *extra):
        cmd = [
            "train",
            "--run",
            "unit",
            "--target",
            "recognition",
            "--recognizer",
            "cnn_ctc",
            "--data",
            self.data,
            "--recognition-epochs",
            "1",
            "--recognition-batch",
            "2",
            "--color-epochs",
            "1",
        ]
        with redirect_stdout(io.StringIO()):
            main([*cmd, *extra])
        return self.out / "unit"

    def test_full_update_export_and_metrics(self):
        run = self.train()
        work = run / "recognition"
        before = CNNCTC.restore(CNN_CTC_WEIGHTS)
        after = CNNCTC.restore(work / "recog_cnn_ctc.pt")
        for branch in ("trunk", "text"):
            pairs = zip(
                getattr(before, branch).parameters(), getattr(after, branch).parameters(), strict=True
            )
            self.assertTrue(any(not torch.equal(p, q) for p, q in pairs), branch)
        history = json.loads((work / "validation.json").read_bytes())
        self.assertEqual(history["epochs"][0]["trained"], 3)
        self.assertNotIn("color_labels", history["epochs"][0])
        for key, value in before.color.state_dict().items():
            self.assertTrue(torch.equal(value, after.color.state_dict()[key]))
        self.assertEqual(history["trainable"], sum(p.numel() for k, p in after.named_parameters() if not k.startswith("color.")))
        self.assertEqual(
            json.loads((run / "run.json").read_bytes())["initial"]["recognition"],
            file_sha256(CNN_CTC_WEIGHTS),
        )
        recognition = RecognitionModel(run / "models")
        self.assertEqual(recognition.size, (168, 48))
        image = np.zeros((64, 160, 3), dtype=np.uint8)
        with torch.no_grad():
            logits, colors = after(torch.from_numpy(normalize(image)[None]))
        self.assertEqual(
            recognition.read(image)[:2], (decode(logits[0].argmax(-1).numpy()), None)
        )
        with redirect_stdout(io.StringIO()):
            main(["evaluate", "--run", "unit", "--data", self.data])
        report = json.loads((run / "test.json").read_bytes())
        self.assertEqual(report["counts"]["rectified"], 2)
        self.assertEqual(report["counts"]["crops"], 1)

    def test_color_only_preserves_ocr_and_running_statistics(self):
        run = self.train("--color-only")
        self.assertTrue((run / "recognition/color.json").is_file())
        before = CNNCTC.restore(CNN_CTC_WEIGHTS).state_dict()
        after = CNNCTC.restore(run / "recognition/recog_cnn_ctc.pt").state_dict()
        for key in before:
            if not key.startswith("color."):
                torch.testing.assert_close(before[key], after[key], atol=0, rtol=0)

    def test_scratch_with_supplement_and_extra_color(self):
        extra = self.root / "supplement"
        extra.mkdir()
        (extra / "train.txt").write_text("a.png 京AIO12临 普通蓝牌\n")
        (extra / "val.txt").write_text("v.png 京A11111 普通蓝牌\n")
        cv2.imwrite(str(extra / "a.png"), np.zeros((64, 160, 3), np.uint8))
        run = self.train("--ctc-scratch", "--cblprd", str(extra), "--color")
        self.assertIsNone(json.loads((run / "run.json").read_bytes())["initial"]["recognition"])
        history = json.loads((run / "recognition/validation.json").read_bytes())
        self.assertEqual(history["samples"], 4)
        self.assertTrue((run / "recognition/color.json").is_file())
