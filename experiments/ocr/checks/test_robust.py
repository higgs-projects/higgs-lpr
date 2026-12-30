import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.ocr.recipe import paired_recipes
from experiments.ocr.spatial_attention.robust import CONFIG
from experiments.ocr.spatial_attention.robust.validation import score
from training.sampling.augmentation import Augmenter
from training.sampling.holdout import quality_slices
from training.sampling.orders import shared_orders
from training.sampling.recipe import load_recipe


class Robust(unittest.TestCase):
    def setUp(self):
        base = load_recipe("mixed")
        base["sampling"].update(max_province_share=0.5, samples_per_epoch=16)
        self.policies = paired_recipes(base, CONFIG["changes"])

    def test_shared_indices(self):
        rows = dict(
            numbers=np.array([f"{p}A{n:05}" for p in "皖川" for n in range(6)] + ["京A19999"]),
            sources=np.array(["crpd"] * 13),
            quality=np.arange(13),
            split=np.array(["train"] * 12 + ["dev"]),
        )
        with TemporaryDirectory() as tmp:
            runs = dict(shared_orders(Path(tmp), rows, self.policies, 3, 3912))
            self.assertEqual([a["folder"] for a in runs.values()], list("aaadd"))
            for name in ("a", "d"):
                order = np.load(Path(tmp) / name / "1.npy")
                self.assertEqual(set(order), set(range(12)))
                self.assertEqual((order < 6).sum(), 8)

    def test_augmented_resume(self):
        policy = self.policies["e"]
        self.assertTrue({"blur", "lighting", "deformation", "scene"} <= policy.keys())
        images = np.random.default_rng(1).integers(0, 256, (16, 48, 160, 3), dtype=np.uint8)
        aug = Augmenter(policy, 3912, 2)
        ids = np.arange(len(images))
        aug(images.copy(), ids)
        resumed = Augmenter(policy, 3912, 2, aug.state())
        expected = aug(images.copy(), ids)
        self.assertFalse(np.array_equal(images, expected))
        np.testing.assert_array_equal(expected, resumed(images.copy(), ids))

    def test_calibration_excludes_dev(self):
        x = np.arange(88, dtype=float).reshape(11, 8)
        source = np.array(["crpd"] * 11)
        train = np.arange(11) < 10
        _, masks, thresholds = quality_slices(x, source, train)
        x[-1, :] = -1
        _, updated, again = quality_slices(x, source, train)
        self.assertEqual(thresholds, again)
        self.assertTrue(masks["bright"][-1] and updated["dark"][-1])

    def test_cross(self):
        truth = np.array(["皖A12345"] * 30 + ["川A12345"] * 30)
        pred = truth.copy()
        pred[:2], pred[-1] = "川A12345", "皖A12345"
        report = score(truth, pred, {"dark": np.ones(60, bool)})
        self.assertEqual((report["wan_to_chuan"], report["chuan_to_wan"]), (2, 1))
        self.assertAlmostEqual(report["prefix_macro"], 0.95)
