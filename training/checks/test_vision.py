"""Model contracts, analytical geometry, gradients and complete tiny training runs."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from training import ALPHABET, COLORS
from training.__main__ import main
from training.checks.test_tasks import fixtures
from training.cli import parse_args
from training.data.paths import settings
from training.data.tasks import check_tasks
from training.geometry import train as geometry
from training.geometry.crop import Cropper, rectangle
from training.geometry.ptn import PTN, bilinear, sampling_grid
from training.inference import RecognitionModel
from training.recognition.labels import targets
from training.recognition.svtr.guidance import SemanticGuidance, neighbors
from training.recognition.svtr.net import SVTR, local_mask
from training.recognition.translprnet.net import TextDecoder, TransLPRNet, text_loss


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

    def test_causal_predictions_and_eos(self):
        decoder = TextDecoder().eval()
        memory = torch.randn(1, 49, 128).expand(2, -1, -1)
        prefixes = torch.tensor([[83, 1, 2, 3], [83, 1, 7, 8]])
        scores = decoder(memory, prefixes)
        torch.testing.assert_close(scores[0, :2], scores[1, :2])
        with torch.no_grad():
            decoder.classifier[-1].weight.zero_()
            decoder.classifier[-1].bias[0] = 100.0
        output = decoder.generate(memory)
        self.assertEqual(output.argmax(-1).count_nonzero().item(), 0)
        logits = torch.randn(2, 9, len(ALPHABET), requires_grad=True)
        text_loss(logits, targets(["京A11111", "粤BD12345"])).backward()
        self.assertFalse(logits.grad[0, 8].any())
        self.assertTrue(logits.grad[0, 7].any())
        self.assertTrue(logits.grad[1, 8].any())

    def test_inverse_mapping_matches_opencv_and_gradients(self):
        q = np.float32([[-0.8, -0.75], [0.84, -0.9], [0.93, 0.68], [-0.95, 0.97]])
        points = torch.tensor(q[None], requires_grad=True)
        grid = sampling_grid(points, 24, 94)
        base = np.float32([[0, 0], [93, 0], [93, 23], [0, 23]])
        yy, xx = np.mgrid[:24, :94]
        expected = cv2.perspectiveTransform(
            np.stack([xx, yy], -1).astype("f"), cv2.getPerspectiveTransform(base, q)
        )
        np.testing.assert_allclose(grid[0].detach().numpy(), expected, atol=1e-6)
        x = torch.randn(1, 3, 24, 94)
        actual = bilinear(x, grid)
        ref = F.grid_sample(x, grid, align_corners=True, padding_mode="border")
        torch.testing.assert_close(actual, ref, atol=2e-5, rtol=1e-5)
        actual.square().mean().backward()
        self.assertGreater(float(points.grad.norm()), 0)
        self.assertTrue(torch.isfinite(points.grad).all())
        torch.testing.assert_close(PTN()(x), x, atol=6e-5, rtol=1e-5)

    def test_ptn_recognition_backward(self):
        model = TransLPRNet()
        ptn = PTN()
        labels = targets(["京A12345", "苏BD12345"])
        text, color = model(torch.randn(2, 3, 224, 224), labels, rectifier=ptn)
        self.assertEqual(text.shape, (2, 9, 83))
        self.assertEqual(color.shape, (2, 5))
        text_loss(text, labels).backward()
        self.assertGreater(float(ptn.corners.layers[-1].weight.grad.norm()), 0)

    def run_pipeline(self, device):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"PLATE_ROOT": tmp}),
            patch("training.pipeline.OUTPUT", Path(tmp) / "output"),
            patch("training.__main__.OUTPUT", Path(tmp) / "output"),
            patch.object(geometry, "OUTPUT", Path(tmp) / "output"),
            redirect_stdout(io.StringIO()),
        ):
            cfg = settings()
            fixtures(cfg)
            scenes = cfg.tasks["detector"]
            summary = check_tasks({"detector": scenes}, published=False)
            (scenes / "metadata").mkdir()
            (scenes / "metadata/dataset.json").write_text(
                json.dumps(dict(task="detector", splits=summary["detector"]))
            )
            geometry.main(
                [
                    "--run",
                    "perspective",
                    "--device",
                    device,
                    "--batch",
                    "2",
                    "--classifier-epochs",
                    "1",
                    "--epochs",
                    "1",
                ]
            )
            output = Path(tmp) / "output"
            ptn = output / "perspective"
            state = json.loads((ptn / "geometry/fit.json").read_bytes())
            self.assertEqual(state["device"], device)
            self.assertEqual(state["ptn"][0]["plates"], 2)
            self.assertTrue(np.isfinite(state["ptn"][0]["corner_mae"]))
            self.assertTrue(PTN.restore(ptn / "geometry/ptn.pt").corners.layers[-1].weight.count_nonzero())
            crop = Cropper(ptn=ptn / "models/ptn.onnx")
            frame = np.zeros((80, 170, 3), np.uint8)
            q = [[10, 20], [145, 3], [146, 50], [8, 60]]
            np.testing.assert_array_equal(Cropper(box=True).corners(frame, q), rectangle(q))
            for key, cls in [("svtr", SVTR), ("translprnet", TransLPRNet)]:
                with self.subTest(model=key, device=device):
                    root = output / key
                    args = ["--target", "recognition", "--recognizer", key, "--run", key]
                    self.assertIsNone(parse_args(["train", *args]).recognition_weights)
                    data = str(cfg.tasks["recognition"])
                    main(
                        [
                            "train",
                            *args,
                            *(["--svtr-guidance"] if key == "svtr" else []),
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
                    self.assertEqual("guidance" in val, key == "svtr")
                    path = root / "recognition" / f"recog_{key}.pt"
                    net = cls.restore(path)
                    self.assertEqual(val["trainable"], sum(p.numel() for p in net.parameters()))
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
