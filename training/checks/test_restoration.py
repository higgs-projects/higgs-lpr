"""Camera pairs, mixture coverage and the paired OCR/correction comparison."""

import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from training import ALPHABET
from training.benchmark import score_teacher
from training.recognition.dual_scale_transformer.correction import CharacterCorrector, compare, type_prior
from training.recognition.dual_scale_transformer.data import augment
from training.recognition.dual_scale_transformer.evaluate import evaluate
from training.recognition.dual_scale_transformer.net import DualScaleTransformer, Prediction
from training.recognition.dual_scale_transformer.restoration import Restorer
from training.recognition.dual_scale_transformer.sampling import mix_indices
from training.recognition.dual_scale_transformer.train import groups
from training.recognition.labels import targets


class RestorationTests(unittest.TestCase):
    def test_mix_is_nested_without_replacement(self):
        indices = np.arange(600)
        small, medium, full = [mix_indices(indices, mode, 512, 842) for mode in ("mix16", "mix40", "full")]
        self.assertEqual(len(small), 84)
        self.assertEqual(len(medium), 205)
        self.assertTrue(set(small) < set(medium) < set(full))
        for mode in ("camera", "restore"):
            np.testing.assert_array_equal(mix_indices(indices, mode, 512, 842), full)
        with self.assertRaises(ValueError):
            mix_indices(indices[:2], "mix40", 512, 842)

    def test_pairs_share_geometry_are_seeded_and_include_identity(self):
        rng = np.random.default_rng(42)
        small, large = [rng.integers(0, 256, (h, w, 3), np.uint8) for h, w in ((64, 160), (128, 320))]
        untouched = small.copy(), large.copy()
        changed = []
        for i in range(16):
            pair = augment(small, large, np.random.default_rng(i), camera=True)
            again = augment(small, large, np.random.default_rng(i), camera=True)
            for x, y in zip(pair, again, strict=True):
                np.testing.assert_array_equal(x, y)
            changed.append(not np.array_equal(pair[0], pair[2]))
            self.assertEqual([x.shape for x in pair], [small.shape, large.shape, small.shape])
        self.assertTrue(any(changed) and not all(changed))
        np.testing.assert_array_equal(small, untouched[0])
        np.testing.assert_array_equal(large, untouched[1])

    def test_high_confidence_is_untouched_and_gradients_are_separate(self):
        model = CharacterCorrector()
        scores = torch.randn(2, 8, len(ALPHABET))
        scores[:, 0, 5] = 100
        scores.requires_grad_()
        aux = torch.randn_like(scores, requires_grad=True)
        slots = torch.randn(2, 8, 128, requires_grad=True)
        y = targets(["京A11223", "粤BE12345"])
        model.prior.copy_(type_prior(y.numpy()))
        changed = model(scores, aux, slots)
        self.assertTrue(torch.equal(scores[:, 0], changed[:, 0]))
        model.loss(changed, scores, y).backward()
        for x in (scores, aux, slots):
            self.assertIsNone(x.grad)
        self.assertGreater(model.context[-1].weight.grad.abs().sum().item(), 0)

    def test_paired_errors_count_whole_plates(self):
        counts = Counter()
        for raw, after in [("X", "Y"), ("Y", "X"), ("Z", "Y"), ("Y", "Y"), ("X", "Z")]:
            compare(counts, "Y", raw, after)
        self.assertEqual(counts, Counter(raw_exact=2, changed=4, rescued=2, spoiled=1, changed_miss=1))

    def test_paired_metric_counts_and_pixel_denominator(self):
        labels = targets(["京A11223", "粤BE12345"])

        class Plates:
            colors = np.array([-1, -1])

            def __len__(self):
                return 2

            def batches(self, batch, device, **kwargs):
                clean = torch.zeros(2, 3, 64, 160)
                noisy = clean.clone()
                noisy[0] += 1
                yield np.arange(2), noisy, clean, clean

        class Teacher(torch.nn.Module):
            corrector = CharacterCorrector()
            color = None

            def forward(self, small, large, *, details):
                scores = F.one_hot(labels, len(ALPHABET)).float()
                return Prediction(scores, scores, None), scores.flip(0), small * 0.5

        data = Plates()
        data.labels = labels.numpy()
        result = evaluate(Teacher(), data, 2, "cpu", camera_seed=9)
        self.assertEqual(result["camera"]["degraded"], 1)
        self.assertAlmostEqual(result["camera"]["output_psnr"], 12.0412, places=4)
        self.assertEqual(result["corrections"]["rescued"], 2)
        image = np.zeros((64, 160, 3), np.uint8)
        groups = {"one": Counter(), "two": Counter()}
        samples = [("one", "京A11223", image, image), ("two", "粤BE12345", image, image)]
        score_teacher(Teacher(), samples, groups, 2, "cpu")
        for g in groups.values():
            self.assertEqual((g["evaluated"], g["raw_exact"], g["rescued"], g["exact"]), (1, 0, 1, 1))

    def check_model(self, device):
        model = DualScaleTransformer()
        model.corrector = CharacterCorrector()
        model.restorer = Restorer()
        model.to(device)
        y = targets(["京A11223", "粤BE12345"])
        model.corrector.prior.copy_(type_prior(y.numpy()))
        optimizer = torch.optim.AdamW(
            [{"params": layer.parameters(), "lr": lr} for layer, lr in groups(model)]
        )
        small = torch.rand(2, 3, 64, 160, device=device)
        large = torch.rand(2, 3, 128, 320, device=device)
        out, raw, restored = model(small, large, details=True)
        torch.testing.assert_close(small, restored, rtol=0, atol=0)
        labels = y.to(device)
        repair = model.corrector.loss(out.characters, raw, labels)
        original = F.cross_entropy(raw.flatten(0, 1), labels.flatten())
        reconstruction = model.restorer.loss(restored, small * 0.7)
        (original + repair + reconstruction).backward()
        for p in (model.corrector.context[-1].weight, model.trunk[0].conv.weight, model.restorer[-2].weight):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0)
        optimizer.step()
        model.eval()
        with torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "recog_dual_scale_transformer.pt"
            torch.save(model.state_dict(), path)
            loaded = DualScaleTransformer.restore(path, device)
            torch.testing.assert_close(model(small, large).characters, loaded(small, large).characters)
            self.assertFalse(torch.equal(loaded(small, large, details=True)[2], small))

    def test_paired_cpu(self):
        self.check_model("cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_paired_mps(self):
        self.check_model("mps")
