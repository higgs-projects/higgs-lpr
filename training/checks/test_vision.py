
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from training import COLORS
from training.__main__ import main
from training.checks.test_tasks import fixtures
from training.cli import parse_args
from training.data.paths import settings
from training.geometry.crop import Cropper, rectangle
from training.inference import RecognitionModel
from training.recognition.svtr.guidance import SemanticGuidance, neighbors
from training.recognition.svtr.net import SVTR, local_mask


class VisionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(211)
        torch.set_num_threads(2)

    def test_sliding_attention_and_global_stage(self):
        mask = local_mask(12, 42)
        self.assertEqual(mask[4 * 42 + 10].eq(0).sum().item(), 7 * 11)
        self.assertLess(mask[41, 42], -100)
        model = SVTR()
        self.assertEqual(sum(m.local for m in model.stages if hasattr(m, "local")), 6)
        text, color = model(torch.rand(2, 3, 48, 168))
        self.assertEqual(text.shape, (2, 42, 86))
        self.assertEqual(color.shape, (2, 5))

    def test_guidance_never_observes_its_target(self):
        labels = torch.arange(1, 9).reshape(1, 8)
        context = neighbors(labels)
        self.assertEqual(context[0, :, 3].tolist(), [[3, 2, 1], [5, 6, 7]])
        self.assertEqual(context[0, 0, 0].tolist(), [0, 0, 0])
        self.assertEqual(context[0, 1, -1].tolist(), [0, 0, 0])
        guide = SemanticGuidance()
        visual = torch.randn(1, 42, 256, requires_grad=True)
        scores = guide(visual, labels)
        changed = labels.clone()
        changed[0, 3] = 7
        torch.testing.assert_close(scores[:, :, 3], guide(visual, changed)[:, :, 3])
        guide.loss(visual.expand(2, -1, -1), ["京A12345", "粤BD12345"]).backward()
        self.assertGreater(visual.grad.norm().item(), 0)
        self.assertGreater(guide.embedding.weight.grad.norm().item(), 0)

    def test_box_crop(self):
        quad = [[10, 20], [145, 3], [146, 50], [8, 60]]
        self.assertEqual(Cropper().corners(None, quad), quad)
        np.testing.assert_array_equal(Cropper(box=True).corners(None, quad), rectangle(quad))
        np.testing.assert_array_equal(rectangle(quad), [[8, 3], [146, 3], [146, 60], [8, 60]])

    def run_pipeline(self, device):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"PLATE_ROOT": tmp}),
            patch("training.pipeline.OUTPUT", Path(tmp) / "output"),
            patch("training.__main__.OUTPUT", Path(tmp) / "output"),
            redirect_stdout(io.StringIO()),
        ):
            cfg = settings()
            fixtures(cfg)
            key = "svtr"
            output = Path(tmp) / "output"
            crop = Cropper()
            frame = np.zeros((80, 170, 3), np.uint8)
            q = [[10, 20], [145, 3], [146, 50], [8, 60]]
            root = output / key
            args = ["--target", "recognition", "--recognizer", key, "--run", key]
            self.assertIsNone(parse_args(["train", *args]).recognition_weights)
            data = str(cfg.tasks["recognition"])
            main(
                [
                    "train",
                    *args,
                    "--svtr-guidance",
                    "--device",
                    device,
                    "--recognition-epochs",
                    "1",
                    "--recognition-batch",
                    "3",
                    "--data",
                    data,
                    "--color",
                    "--color-epochs",
                    "1",
                ]
            )
            main(["evaluate", "--run", key, "--data", data])
            val = json.loads((root / "recognition/validation.json").read_bytes())
            self.assertEqual(val["epochs"][0]["trained"], 3)
            self.assertEqual(val["device"], device)
            self.assertIn("guidance", val)
            path = root / "recognition" / f"recog_{key}.pt"
            net = SVTR.restore(path)
            self.assertEqual(val["trainable"], sum(p.numel() for k, p in net.named_parameters() if not k.startswith("color.")))
            result = json.loads((root / "test.json").read_bytes())
            self.assertEqual(result["recognizer"], key)
            self.assertEqual(result["counts"]["rectified"], 2)
            recognition = RecognitionModel(root / "models")
            self.assertEqual(recognition.recognizer, key)
            _, color, _ = recognition.read(crop(frame, q, recognition.size))
            self.assertIn(color, COLORS)

    def test_cpu_training_and_export(self):
        self.run_pipeline("cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_mps_training_and_export(self):
        self.run_pipeline("mps")
