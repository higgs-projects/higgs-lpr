"""Ablation controls, protected holdouts, row routing and joint teacher gradients."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from training import ALPHABET, file_sha256
from training.recognition.dual_scale_transformer.net import DualScaleTransformer
from training.recognition.dual_scale_transformer.rows import RowGate, flatten_rows
from training.recognition.dual_scale_transformer.sampling import append_crops, draw
from training.recognition.dual_scale_transformer.supervision import PROVINCES, AuxiliaryHeads
from training.recognition.dual_scale_transformer.train import groups
from training.recognition.labels import targets


class CurriculumTests(unittest.TestCase):
    def test_same_budget_covers_every_plate_and_rare_prefixes(self):
        first = np.repeat([1, 2], [9000, 1000])
        hard = np.arange(len(first)) % 5 == 0
        summaries = []
        for recipe in ("control", "balance", "hard"):
            order, stats = draw(first, hard, 20000, recipe, 842)
            self.assertTrue((np.bincount(order) >= 1).all())
            self.assertEqual(len(order), 20000)
            self.assertEqual(stats, draw(first, hard, 20000, recipe, 842)[1])
            summaries.append(stats)
        self.assertGreater(summaries[1]["prefixes"]["津"], summaries[0]["prefixes"]["津"])
        self.assertGreater(summaries[2]["hard_draws"], summaries[1]["hard_draws"])
        with self.assertRaises(ValueError):
            draw(first, hard, 5000, "control", 842)
        extra = np.append(first, [2, 1, 3])
        orders = [draw(extra, hard, 20000, name, 842)[0] for name in ("synthetic", "rows", "joint")]
        self.assertTrue(all(np.array_equal(order, orders[0]) for order in orders))
        np.testing.assert_array_equal(np.bincount(orders[0])[-3:], np.ones(3))

    def test_reject_synthetic_validation_id_and_modified_index(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = root / "datasets/cblprd/index.jsonl"
            index.parent.mkdir(parents=True)
            index.write_text(json.dumps(dict(source="cblprd", origin_split="val")))
            for digest in (file_sha256(index), "invalid"):
                with self.assertRaises(ValueError):
                    append_crops(SimpleNamespace(), root, np.array([0]), digest)

    def test_row_gate_preserves_single_rows_and_concatenates_top_first(self):
        gate = RowGate()
        small = torch.ones(2, 3, 64, 160)
        small[:, :, :26] = -1
        large = small.repeat_interleave(2, 2).repeat_interleave(2, 3)
        with torch.no_grad():
            gate[-1].weight.zero_()
            for sign in (-1, 1):
                gate[-1].bias.copy_(torch.tensor([0, sign * 10]))
                for x, routed in zip((small, large), gate.route(small, large), strict=True):
                    self.assertTrue(torch.equal(routed, flatten_rows(x) if sign > 0 else x))
                    if sign > 0:
                        self.assertLess(float(routed[..., 10].mean()), -0.5)
                        self.assertGreater(float(routed[..., -10].mean()), 0.5)

    def check_joint(self, device):
        self.assertEqual(len(PROVINCES), 31)
        model = DualScaleTransformer()
        model.row_gate = RowGate().requires_grad_(False)
        model.supervision = AuxiliaryHeads()
        model.to(device)
        self.assertEqual(
            {id(p) for g, _ in groups(model) for p in g.parameters()},
            {id(p) for p in model.parameters() if p.requires_grad},
        )
        x = torch.rand(2, 3, 64, 160, device=device)
        y = torch.rand(2, 3, 128, 320, device=device)
        labels = targets(["京A11223", "粤BD00000"])
        pred, (ctc, province) = model(x, y, targets=labels)
        self.assertEqual(pred.characters.shape, (2, 8, len(ALPHABET)))
        (ctc + province).backward()
        for branch in [model.supervision.sequence, model.supervision.province, model.trunk]:
            p = next(branch.parameters())
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0)
        model.eval()
        with torch.no_grad(), TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            torch.save(model.state_dict(), path)
            restored = DualScaleTransformer.restore(path, device)
            torch.testing.assert_close(restored(x, y).characters, model(x, y).characters)
            _, (_, p) = model(x, y, targets=targets(["学A12345", "警B11111"]))
            self.assertEqual(p.item(), 0)

    def test_joint_cpu(self):
        self.check_joint("cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_joint_mps(self):
        self.check_joint("mps")
