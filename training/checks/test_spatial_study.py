"""Supervised-only ablations, label-based sequence metrics and independent CTC scoring."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from experiments.ocr.spatial_attention import ablation
from experiments.ocr.spatial_attention.report import effects
from experiments.ocr.svtr.diagnose import inspect, path_score
from training.recognition.labels import targets
from training.recognition.layers import ctc
from training.recognition.sequence_metrics import sequence_counts
from training.recognition.spatial_attention.net import SpatialAttention


class StudyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3912)
        torch.set_num_threads(1)

    def test_matched_effects_require_complete_four_way_results(self):
        rows = {
            name: {"crpd": dict(plates=200, exact=n, too_short=200 - n, repeat_exact=n - 80)}
            for name, n in zip(("heads", "length", "repeat", "both"), (180, 184, 183, 186), strict=True)
        }
        self.assertEqual(effects(rows), ["| crpd | +2.000 | +1.500 | +3.000 | -0.500 | -6 | +6 |"])
        del rows["length"]
        self.assertEqual(effects(rows), [])

    def test_padding_and_repeats_are_not_collapsed(self):
        counts = Counter()
        for truth, decoded in (
            ("粤A00111", "粤A00111"),
            ("湘A22345", "湘A2345"),
            ("粤A12345", "粤A122345"),
            ("京AD12345", "京A12345"),
        ):
            sequence_counts(counts, truth, decoded)
        self.assertEqual((counts["repeat"], counts["repeat_exact"]), (2, 1))
        self.assertEqual((counts["lost_repeat"], counts["added_repeat"]), (1, 1))
        self.assertEqual((counts["7_to_8"], counts["8_to_7"], counts["other_length"]), (1, 1, 1))

    def test_length_and_copy_gradients(self):
        labels = torch.tensor([[1, 1, 2, 0], [1, 2, 1, 1]])
        scores = torch.zeros(2, 4, 3, requires_grad=True)
        base = ablation.supervised_loss(scores, labels)
        expected = F.cross_entropy(scores.flatten(0, 1), labels.flatten())
        torch.testing.assert_close(base, expected)
        length = ablation.supervised_loss(scores, labels, length=1) - base
        copy = ablation.supervised_loss(scores, labels, repeat=1) - base
        g = torch.autograd.grad(length, scores, retain_graph=True)[0]
        self.assertLess(float(g[0, 3, 0]), 0)
        self.assertGreater(float(g[1, 3, 0]), 0)
        g = torch.autograd.grad(copy, scores)[0]
        self.assertLess(float(g[0, 1, 1]), 0)
        self.assertGreater(float(g[0, 2, 1]), 0)
        self.assertEqual(float(g[0, 3].abs().sum()), 0)

    def test_ctc_probability_includes_blank_separated_repeats(self):
        logits = torch.randn(10, len(ctc.SYMBOLS), dtype=torch.double)
        logp = logits.log_softmax(-1)
        for text in ("", "A", "AAB", "AAAB", "粤A11223"):
            ids = torch.tensor([ctc.SYMBOLS.index(ch) for ch in text], dtype=torch.long)
            loss = F.ctc_loss(logp[:, None], ids, (10,), (len(text),), reduction="sum")
            self.assertAlmostEqual(path_score(logp.numpy(), text), -loss.item(), places=8)
        counts = Counter()
        a = ctc.SYMBOLS.index("A")
        inspect(np.eye(len(ctc.SYMBOLS))[[a, a, 0, a]], "AA", counts)
        self.assertEqual(counts["exact"], 1)

    def test_independent_arms_and_resume(self):
        data = (
            torch.randn(6, 8, 128),
            torch.randn(6, 140),
            torch.empty(6, 0),
            targets(["粤A11223", "皖AD12345"] * 3),
            torch.tensor([0, 1, -1, 2, -1, 0]),
        )
        args = SimpleNamespace(recognition_device="cpu", recognition_epochs=1, recognition_batch=3)
        for arm in ablation.ARMS:
            with (
                self.subTest(arm=arm),
                tempfile.TemporaryDirectory() as work,
                patch.object(ablation, "epoch_order", return_value=np.arange(6)),
            ):
                model = SpatialAttention().eval()
                before = {name: p.clone() for name, p in model.named_parameters()}
                folder = Path(work)
                ablation.train_arm(model, args, folder, data, data, ablation.options(arm))
                for name, p in model.named_parameters():
                    if not p.requires_grad:
                        torch.testing.assert_close(p, before[name], rtol=0, atol=0)
                self.assertEqual(
                    model.spatial.classifier.weight.requires_grad, arm not in ("context", "color")
                )
                self.assertEqual(model.color[0].weight.requires_grad, arm == "color")
                self.assertEqual(model.spatial.slot_context.conv1.conv.weight.requires_grad, arm != "color")
                report = json.loads((folder / "validation.json").read_bytes())
                self.assertEqual(report["epochs"][0]["sequence"]["repeat"], 3)
                restored = SpatialAttention()
                ablation.train_arm(restored, args, folder, data, data, ablation.options(arm))
                for a, b in zip(model.parameters(), restored.parameters(), strict=True):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
