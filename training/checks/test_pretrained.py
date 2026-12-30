"""Small offline checks. Extra upstream downloads remain optional on a fresh checkout."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from training import PRETRAINED
from training.pretrained import WEIGHTS, ensure
from training.pretrained.lprnet import LPRNet
from training.pretrained.svtr import backbone, transfer


class WeightChecks(unittest.TestCase):
    def test_reject_bad_download_and_preserve_local_file(self):
        with tempfile.TemporaryDirectory() as tmp, patch("training.pretrained.urlopen") as fetch:
            response = io.BytesIO(b"bad bytes")
            response.geturl = lambda: WEIGHTS["svtr"].url
            fetch.return_value = response
            folder = Path(tmp)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                ensure("svtr", download=True, folder=folder)
            self.assertFalse(list(folder.iterdir()))
            path = folder / WEIGHTS["svtr"].filename
            path.write_bytes(b"existing")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                ensure("svtr", download=True, folder=folder)
            self.assertEqual(path.read_bytes(), b"existing")
            fetch.assert_called_once()

    @unittest.skipUnless((PRETRAINED / WEIGHTS["lprnet"].filename).exists(), "optional LPRNet")
    def test_lprnet_readout(self):
        with torch.inference_mode():
            result = LPRNet.restore()(torch.zeros(1, 3, 24, 94))
        self.assertEqual(result.shape, (1, 18, 68))
        self.assertTrue(result.isfinite().all())

    @unittest.skipUnless((PRETRAINED / WEIGHTS["svtr"].filename).exists(), "optional SVTR-T")
    def test_svtr_paddle_projection(self):
        source = backbone()
        model = transfer(source)
        for stage, depth in enumerate((3, 6, 3)):
            for index in range(depth):
                layer = model.stages[stage * 2].layers[index].attention
                prefix = f"blocks{stage + 1}.{index}.mixer.qkv."
                x = torch.randn(2, layer.query.in_features)
                y = torch.cat([layer.query(x), layer.key_value(x)], -1)
                expected = x @ source[prefix + "weight"] + source[prefix + "bias"]
                torch.testing.assert_close(y, expected, atol=1e-5, rtol=1e-4)
        self.assertEqual(model.text[-1].out_features, 86)
        self.assertEqual(model.color.out_features, 5)
