"""FP32 paired measurement and reference parity on synthetic crops."""

import unittest

import numpy as np
import torch

from training.recognition import INITIAL_WEIGHTS, INPUTS
from training.recognition.networks import RECOGNITION_MODELS


class TestPaired(unittest.TestCase):
    def test_unknown_and_missing(self):
        from collections import Counter, defaultdict

        from training.evaluation.paired import add, table

        groups, confusion = defaultdict(Counter), Counter()
        result = (("闽A12345", None), ("闽A12345", None), ("粤A12345", "蓝"))
        for pred in (None, result):
            add(groups, confusion, {"subset": "blur"}, {"number": "粤A12345"}, "unknown", pred)
        self.assertEqual(groups["汇总", "全部"]["fixed"], 1)
        self.assertEqual(groups["底色", "未知"]["invalid"], 1)
        self.assertEqual(confusion["blur", "ref", "粤", "闽"], 1)
        self.assertEqual(next(table(groups, "clearlpr"))[6], 50)
        self.assertEqual(next(table(groups, "clearlpr"))[-2:], ["", ""])
        add(groups, confusion, {"subset": "blur"}, {"number": "粤A12345", "color": "蓝"}, "unknown", result)
        self.assertEqual(next(table(groups, "clearlpr", color_ready=False))[-1], "")

    def test_batch_reference(self):
        from training import MODELS as model_root
        from training.evaluation.paired import ClearLPRReference, CNNCTCReference, paired
        from training.inference import RecognitionModel

        torch.set_num_threads(1)
        for key, ref in (("cnn_ctc", CNNCTCReference), ("clearlpr", ClearLPRReference)):
            w, h = INPUTS[key].size
            x = np.random.default_rng(3912).integers(256, size=(h, w, 3), dtype=np.uint8)
            pair = ref.restore(INITIAL_WEIGHTS[key]), RECOGNITION_MODELS[key].restore(INITIAL_WEIGHTS[key])
            native = RecognitionModel(model_root, recognizer=key + "_ref", threads=1)
            with torch.inference_mode():
                for double in (True, False):
                    raw, reference, trained = paired(pair, key, [(x, double)], "cpu")[0]
                    self.assertEqual(reference[0], native.read(x, double_row=double)[0])
                    self.assertEqual(raw[0], trained[0])
