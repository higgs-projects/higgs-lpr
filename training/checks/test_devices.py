"""Verify device selection, one-epoch training and portable recognition weights."""

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from training.__main__ import main
from training.checks.test_tasks import fixtures
from training.cli import parse_args
from training.data.paths import settings
from training.inference import RecognitionModel
from training.recognition import CLEARLPR_WEIGHTS


class DeviceTests(unittest.TestCase):
    def test_device_routing(self):
        # Do not depend on whether this workstation has an optional colour library.
        root = self.enterContext(TemporaryDirectory())
        base = ["train", "--run", "unit", "--device", "mps", "--root", root]
        both = parse_args(base + ["--parallel"])
        self.assertEqual((both.detector_device, both.recognition_device), ("mps", "mps"))
        split = parse_args(base + ["--recognition-device", "cpu"])
        self.assertEqual((split.detector_device, split.recognition_device), ("mps", "cpu"))
        for key in ("clearlpr", "cnn_ctc"):
            color = parse_args(base + ["--target", "recognition", "--recognizer", key, "--color-only"])
            self.assertEqual(color.recognition_device, "mps")

    def check_training(self, device, key):
        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"PLATE_ROOT": tmp}),
            patch("training.pipeline.OUTPUT", Path(tmp) / "output"),
            redirect_stdout(io.StringIO()),
        ):
            cfg = settings()
            fixtures(cfg)
            work = Path(tmp) / "output/unit/recognition"
            options = ["--recognition-width", "512"] if key == "clearlpr" else []
            main(
                [
                    "train",
                    "--run",
                    "unit",
                    "--target",
                    "recognition",
                    "--recognizer",
                    key,
                    "--data",
                    str(cfg.tasks["recognition"]),
                    "--device",
                    device,
                    "--recognition-epochs",
                    "1",
                    "--recognition-batch",
                    "2",
                    "--color",
                    "--color-epochs",
                    "1",
                    *options,
                ]
            )
            report = json.loads((work / "validation.json").read_bytes())
            recognition = RecognitionModel(work.parent / "models")
            self.assertEqual(recognition.path.name, f"recog_{key}.onnx")
            self.assertEqual(report["device"], device)
            self.assertEqual(json.loads((work / "color.json").read_bytes())["device"], device)
            checkpoint = torch.load(work / f"recog_{key}.pt", weights_only=True)
            self.assertTrue(
                all(v.device.type == "cpu" for v in checkpoint.get("state_dict", checkpoint).values())
            )
            if key == "clearlpr":
                from training.recognition.clearlpr.net import spatial_state

                before = spatial_state(CLEARLPR_WEIGHTS)
                for name in ("trunk.0.conv.weight", "spatial.attn_proj.weight"):
                    self.assertTrue(torch.equal(before[name], checkpoint[name]))
                name = "spatial.classifier.weight"
                self.assertFalse(torch.equal(before[name], checkpoint[name]))

    def test_clearlpr_cpu(self):
        self.check_training("cpu", "clearlpr")

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_mps_training(self):
        for key in ("clearlpr", "cnn_ctc"):
            with self.subTest(model=key):
                self.check_training("mps", key)
