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
        for options in ([], [str(SAMPLE.parent), "--recognizer", "cnn_ctc"], ["--crop"]):
            with self.subTest(options=options), redirect_stdout(io.StringIO()) as output:
                demo.main(options)
                self.assertIn("皖AD45889  绿牌", output.getvalue())
                if "--crop" not in options:
                    self.assertIn("单层  检测分", output.getvalue())

    def test_latency_selects_the_same_photo_and_reader(self):
        with (
            patch("sys.argv", ["tests.latency", "--recognizer", "cnn_ctc", "--repeats", "1"]),
            redirect_stdout(io.StringIO()) as output,
        ):
            latency.main()
        result = json.loads(output.getvalue())
        self.assertEqual(result["image"], [1160, 720, 3])
        self.assertEqual(result["recognizer"], "cnn_ctc")
        self.assertEqual(set(result["models"]), {"pose26.onnx", "recog_cnn_ctc.onnx"})
