"""Small offline checks. Extra upstream downloads remain optional on a fresh checkout."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from training import MODELS
from training.pretrained import WEIGHTS, ensure
from training.pretrained.lprnet import LPRNet
from training.pretrained.svtr import backbone, matches_transfer, transfer


class WeightChecks(unittest.TestCase):
    def test_training_outputs_and_references(self):
        from training.recognition import CHECKPOINT_FILES, INITIAL_WEIGHTS, INPUTS, ONNX_FILES

        self.assertEqual(set(INPUTS), {"cnn_ctc", "clearlpr", "svtr"})
        self.assertEqual(set(INITIAL_WEIGHTS), {"cnn_ctc", "clearlpr"})
        self.assertEqual(set(ONNX_FILES), set(INPUTS) | {"cnn_ctc_ref", "clearlpr_ref"})
        for model in INPUTS:
            self.assertEqual(CHECKPOINT_FILES[model], f"recog_{model}.pt")
            self.assertEqual(ONNX_FILES[model], f"recog_{model}.onnx")


    def test_only_position_interpolation_allows_rounding(self):
        expected = {"position": torch.ones(1), "other": torch.zeros(1)}
        self.assertTrue(matches_transfer(expected, dict(expected, position=torch.tensor([1.0000005]))))
        self.assertFalse(matches_transfer(expected, dict(expected, position=torch.tensor([1.00001]))))
        self.assertFalse(matches_transfer(expected, dict(expected, other=torch.tensor([1e-8]))))
        self.assertFalse(matches_transfer(expected, {"position": torch.ones(1)}))

    def test_reference_locations(self):
        for key, item in WEIGHTS.items():
            self.assertTrue(item.path.is_relative_to(MODELS / "reference"))
            meta = json.loads((item.path.parent / "source.json").read_bytes())
            self.assertEqual(meta["checkpoint_sha256"], item.sha256)
            if key in ("svtr", "lprnet", "detector"):
                self.assertEqual(meta["local_file"], item.path.name)
            if key in ("svtr", "lprnet"):
                self.assertEqual(meta["url"], item.url)
            if item.path.exists():
                self.assertEqual(ensure(key), item.path)

    def test_pose26_uses_upstream_checkpoint_for_training_and_export(self):
        from training.detector import INITIAL_WEIGHTS
        from training.pipeline import initial

        path = ensure("detector")
        self.assertEqual(path, MODELS / "reference/we0091234/pose26/pose26.pt")
        self.assertEqual(INITIAL_WEIGHTS, path)
        self.assertEqual(initial("detector", None), path)
        source = json.loads((path.parent / "source.json").read_bytes())
        self.assertEqual(source["action"], "reference")
        self.assertEqual(source["export"]["action"], "export")

    def test_reject_bad_download_and_preserve_local_file(self):
        with tempfile.TemporaryDirectory() as tmp, patch("training.pretrained.urlopen") as fetch:
            response = io.BytesIO(b"bad bytes")
            response.geturl = lambda: WEIGHTS["svtr"].url
            fetch.return_value = response
            folder = Path(tmp)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                ensure("svtr", download=True, folder=folder)
            self.assertFalse(list(folder.iterdir()))
            path = folder / WEIGHTS["svtr"].path.name
            path.write_bytes(b"existing")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                ensure("svtr", download=True, folder=folder)
            self.assertEqual(path.read_bytes(), b"existing")
            fetch.assert_called_once()

    @unittest.skipUnless(WEIGHTS["lprnet"].path.exists(), "optional LPRNet")
    def test_lprnet_readout(self):
        with torch.inference_mode():
            result = LPRNet.restore()(torch.zeros(1, 3, 24, 94))
        self.assertEqual(result.shape, (1, 18, 68))
        self.assertTrue(result.isfinite().all())

    @unittest.skipUnless(WEIGHTS["svtr"].path.exists(), "optional SVTR-T")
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
