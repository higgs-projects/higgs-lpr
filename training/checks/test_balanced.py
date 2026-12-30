"""Exercise sampling and actual model input preparation without fitting any model."""

import unittest
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from training.data.manifest import PlateSample, number_id
from training.recognition import INPUTS
from training.recognition.clearlpr.train import online_inputs
from training.recognition.train import batches
from training.sampling.balanced import pair_indices, stratum, weights
from training.sampling.recipe import load_recipe
from training.sampling.samples import read_batch


class BalancedTests(unittest.TestCase):
    def test_group_rarity_and_double_row_are_independent(self):
        plates = [
            dict(number=n, double_row=i == 1) for i, n in enumerate(("皖A11111", "皖A11111", "川A11111"))
        ]
        strata = [
            stratum(dict(source="crpd", subset=group), p)
            for group, p in zip(("double", "double", "single"), plates, strict=True)
        ]
        self.assertFalse(strata[0].double)
        numbers = [p["number"] for p in plates]
        for alpha, rare in [(0.25, 0), (0.30, 0.20)]:
            values = weights(numbers, strata, alpha, rare, 1.8)
            np.testing.assert_allclose(values, [2 ** (-alpha - rare), 1.8 * 2 ** (-alpha - rare), 1])

    def test_pairing_respects_layout_type_length_and_holdouts(self):
        plates = [
            dict(number="皖A11111", color="蓝"),
            dict(number="桂B22222", plate_type="普通蓝牌"),
            dict(number="粤C33333", color="蓝", double_row=True),
            dict(number="川D44444", color="黄"),
            dict(number="京ED55555", color="绿"),
            dict(number="鲁F66666D", color="绿"),
            dict(number="京G777777", color="蓝"),
            dict(number="123456使", plate_type="黑色车牌"),
        ]
        numbers = [p["number"] for p in plates]
        strata = [stratum({}, p) for p in plates]
        partners = defaultdict(list)
        for i, s in enumerate(strata):
            if s.pair_key:
                partners[s.pair_key].append(i)
        order = np.tile(np.arange(len(plates)), 50)

        def pairs(blocked=(), hashes=()):
            return pair_indices(
                np.random.default_rng(42), order, numbers, strata, partners, 1, blocked, hashes
            )

        self.assertEqual(set(pairs()), {-1, 0, 1})
        self.assertTrue(np.all(pairs({"皖B22222"}, {number_id("桂A11111")}) == -1))

    def test_pixels_and_targets_follow_the_saved_pairs_across_models(self):
        data = []
        for n, value in [("皖A11111", 20), ("桂B22222", 220)]:
            png = cv2.imencode(".png", np.full((48, 168, 3), value, np.uint8))[1]
            data.append(PlateSample(png.tobytes(), None, n, 1))
        order = np.array([[1, -1], [0, 1], [0, -1]])
        self.assertTrue(online_inputs(load_recipe("balanced")))
        self.assertFalse(online_inputs(load_recipe("baseline")))
        with ThreadPoolExecutor(2) as pool:
            for key in ("clearlpr", "cnn_ctc", "svtr"):
                spec = INPUTS[key]
                images, numbers, ids = read_batch(data, order, spec.size, pool)
                self.assertEqual(numbers, ["桂B22222", "皖B22222", "皖A11111"])
                self.assertEqual(ids.tolist(), [1, 0, 0])
                self.assertEqual(images[:, 0, 0, 0].tolist(), [220, 20, 20])
                self.assertEqual(images[:, 0, -1, 0].tolist(), [220, 220, 20])
                if spec.ctc:
                    _, targets, colors = next(batches(data, 2, "cpu", pool, spec, indices=order[1:]))
                    self.assertEqual(targets, numbers[1:])
                    self.assertEqual(colors.tolist(), [1, 1])
