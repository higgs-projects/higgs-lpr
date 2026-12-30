"""Exercise the public Python commands with the untouched CCPD test image."""

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from tests import SAMPLE, demo, latency
from training import file_sha256


class DemoTests(unittest.TestCase):
    def test_ccpd_sample_and_folder(self):
        self.assertEqual(
            file_sha256(SAMPLE), "2113cb567dc169cae50eba6632e060616c9b09eaa8cf7133cef48fda6473b111"
        )
        for options in (
            [],
            [str(SAMPLE.parent), "--recognizer", "cnn_ctc"],
            ["--recognizer", "cnn_ctc_ref"],
            ["--crop"],
        ):
            with self.subTest(options=options), redirect_stdout(io.StringIO()) as output:
                demo.main(options)
                self.assertIn("皖AD45889  绿牌", output.getvalue())
                if "--crop" not in options:
                    self.assertIn("单层  检测分", output.getvalue())

    def test_clearlpr_ref_has_no_color_and_preserves_repeated_digits(self):
        with redirect_stdout(io.StringIO()) as output:
            demo.main(["--recognizer", "clearlpr_ref"])
        self.assertIn("皖AD45889  未提供底色", output.getvalue())

    def test_second_zero_is_only_normalized_in_regional_display(self):
        self.assertEqual(demo.plate_label("粤OA0069", "蓝"), "粤OA0069  蓝牌")
        result = demo.plate_label("粤0A0069", "蓝")
        self.assertTrue(result.startswith("粤OA0069  蓝牌"))
        self.assertIn("原始读数 粤0A0069", result)
        for text in ("粤A00009", "粤0123456", "使012345", "粤1A0069", "粤0O0069"):
            self.assertEqual(demo.plate_label(text, "蓝"), f"{text}  蓝牌")

    def test_shared_display_rules(self):
        self.assertEqual(demo.rules.display_number("使012345", reference=True), "使O12345")
        self.assertTrue(demo.rules.plausible("粤OA0069", False, .9, .9))
        self.assertFalse(demo.rules.plausible("粤OA0069", False, .9, .5))
        self.assertTrue(demo.rules.plausible("皖1234567", True, .9, .9))
        self.assertFalse(demo.rules.plausible("皖1234567", False, .9, .9))

    def test_latency_selects_the_same_photo_and_recognition_model(self):
        with (
            patch("sys.argv", ["tests.latency", "--recognizer", "cnn_ctc", "--repeats", "1"]),
            redirect_stdout(io.StringIO()) as output,
        ):
            latency.main()
        result = json.loads(output.getvalue())
        self.assertEqual(result["image"], [1160, 720, 3])
        self.assertEqual(result["recognizer"], "cnn_ctc")
        self.assertEqual(set(result["models"]), {"pose26.onnx", "recog_cnn_ctc.onnx"})
