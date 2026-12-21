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
from training.data.tasks import check_tasks
from training.inference import Reader
from training.recognition import SPATIAL_ATTENTION_WEIGHTS
from training.recognition.dual_scale_transformer.evaluate import load_run
from training.recognition.dual_scale_transformer.train import train as train_teacher


class DeviceTests(unittest.TestCase):
    def test_device_routing(self):
        base = ["train", "--run", "unit", "--device", "mps"]
        both = parse_args(base + ["--parallel"])
        self.assertEqual((both.detector_device, both.recognition_device), ("mps", "mps"))
        split = parse_args(base + ["--recognition-device", "cpu"])
        self.assertEqual((split.detector_device, split.recognition_device), ("mps", "cpu"))
        for key in ("spatial_attention", "cnn_ctc"):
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
            if key == "dual_scale_transformer":
                scenes = cfg.tasks["detector"]
                splits = check_tasks({"detector": scenes}, published=False)["detector"]
                (scenes / "metadata").mkdir()
                (scenes / "metadata/dataset.json").write_text(
                    json.dumps(dict(task="detector", splits=splits))
                )
                train_teacher(scenes, work, device, 1, 2, 842, color=cfg.tasks["color"], color_epochs=1)
                _, report = load_run(work, "cpu")
            else:
                options = ["--recognition-width", "512"] if key == "spatial_attention" else []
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
                reader = Reader(work.parent / "models")
                self.assertEqual(reader.path.name, f"recog_{key}.onnx")
            self.assertEqual(report["device"], device)
            self.assertEqual(json.loads((work / "color.json").read_bytes())["device"], device)
            checkpoint = torch.load(work / f"recog_{key}.pt", weights_only=True)
            self.assertTrue(
                all(v.device.type == "cpu" for v in checkpoint.get("state_dict", checkpoint).values())
            )
            if key == "spatial_attention":
                before = torch.load(SPATIAL_ATTENTION_WEIGHTS, map_location="cpu", weights_only=True)
                for name in ("trunk.0.conv.weight", "spatial.attn_proj.weight"):
                    self.assertTrue(torch.equal(before[name], checkpoint[name]))
                name = "spatial.classifier.weight"
                self.assertFalse(torch.equal(before[name], checkpoint[name]))

    def test_spatial_attention_cpu(self):
        self.check_training("cpu", "spatial_attention")

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_mps_training(self):
        for key in ("spatial_attention", "cnn_ctc", "dual_scale_transformer"):
            with self.subTest(model=key):
                self.check_training("mps", key)
