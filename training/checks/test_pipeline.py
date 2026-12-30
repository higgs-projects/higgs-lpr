"""No user images, downloads or training jobs are needed."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch
from PIL import Image

from training import ALPHABET, COLORS, MODELS, file_sha256
from training.cli import parse_args
from training.data import cblprd
from training.data.library import ccpd
from training.data.manifest import SPLITS, audit, check_plate, crops
from training.detector.train import stage_image, train
from training.evaluate import evaluate, iou
from training.inference import Detector, RecognitionModel
from training.recognition import CLEARLPR_WEIGHTS
from training.recognition.clearlpr.net import ClearLPR, ClearLPRReference, widen_context
from training.recognition.clearlpr.train import joint_loss
from training.recognition.labels import decode, targets


class DatasetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.quad = [[2, 2], [37, 2], [37, 16], [2, 16]]
        for i, split in enumerate(SPLITS):
            folder = self.root / split
            folder.mkdir()
            cv2.imwrite(str(folder / "photo.png"), np.full((20, 40, 3), 20*i, np.uint8))
            plate = dict(number=f"粤B1234{i}", double_row=False, corners=self.quad)
            record = dict(image="photo.png", plates=[plate])
            (folder / "labels.jsonl").write_text(json.dumps(record))

    def test_crops_and_shapes(self):
        counts = audit(self.root)
        self.assertEqual(counts["val"]["plates"], 1)
        image, number, color = next(crops(self.root, "train"))
        self.assertEqual(image.shape, (64, 160, 3))
        self.assertEqual((number, color), ("粤B12340", -1))
        self.assertAlmostEqual(iou(self.quad, self.quad), 1)

    def test_detector_preserves_jpeg_and_annotation_orientation(self):
        source = self.root / "source.jpg"
        image = Image.new("RGB", (40, 20))
        image.save(source)
        self.assertEqual(stage_image(source, self.root / "plain"), (40, 20))
        self.assertEqual((self.root / "plain.jpg").read_bytes(), source.read_bytes())
        exif = Image.Exif()
        exif[274] = 6
        image.save(source, exif=exif)
        self.assertEqual(stage_image(source, self.root / "rotated"), (40, 20))
        self.assertEqual(cv2.imread(str(self.root / "rotated.png")).shape[:2], (20, 40))

    def test_detector_fine_tunes_all_layers_and_cleans_up_on_failure(self):
        args = parse_args(["train", "--target", "detector", "--run", "det", "--data", str(self.root)])
        work = self.root / "detector"
        work.mkdir()

        def verify(**kwargs):
            self.assertEqual(kwargs["freeze"], 0)
            self.assertEqual(kwargs["fraction"], 1.0)
            stage = Path(kwargs["data"]).parent
            for kind in ("labels", "images"):
                self.assertEqual({p.name for p in (stage / kind).iterdir()}, {"train", "val"})
            raise RuntimeError("interrupted")

        with patch("ultralytics.YOLO") as model:
            model.return_value.train.side_effect = verify
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                train(args, work)
            model.assert_called_once_with(str(MODELS / "reference/we0091234/pose26/pose26.pt"), task="pose")
        self.assertFalse(list(work.glob("data-*")))
        self.assertTrue((self.root / "train/photo.png").exists())

    def test_ccpd_mirror_coordinates(self):
        name = "01-0_0-2&2_37&16-37&16_2&16_2&2_37&2-0_0_1_2_3_4_5-0-0.jpg"
        self.assertEqual(ccpd.annotation(name)["corners"], self.quad)
        self.assertEqual(ccpd.annotation(name), ccpd.annotation(name.replace("&", ",")))

    def test_duplicate_number(self):
        shutil.copy(self.root / "val/labels.jsonl", self.root / "test/labels.jsonl")
        with self.assertRaisesRegex(ValueError, "val/test"):
            audit(self.root)

    def test_duplicate_image(self):
        shutil.copy(self.root / "train/photo.png", self.root / "test/photo.png")
        with self.assertRaisesRegex(ValueError, "Duplicate image"):
            audit(self.root)

    def test_geometry(self):
        for q in (self.quad[::-1], self.quad[2:] + self.quad[:2], [[0, 0]]*4):
            with self.assertRaises(ValueError):
                check_plate(dict(number="粤B12345", double_row=False, corners=q), 40, 20)

    def test_cblprd_supplement(self):
        root = self.root / "synthetic"
        root.mkdir()
        # Exclude real test IDs, synthetic validation IDs, copied test bytes and repeated labels.
        (root / "val.txt").write_text("holdout.jpg 沪B11111 普通蓝牌\n")
        (root / "train.txt").write_text(
            "a.jpg 粤B12342 普通蓝牌\nb.jpg 沪B11111 普通蓝牌\n"
            "c.png 沪B22222 普通蓝牌\nd.jpg 京AD12345 新能源小型车\n"
            "e.jpg 京AD12345 新能源小型车\nf.jpg 京AD12346 新能源小型车\n"
            "g.jpg 川C33333 双层黄牌\n"
        )
        shutil.copy(self.root / "test/photo.png", root / "c.png")
        for i, name in enumerate("defg"):
            cv2.imwrite(str(root / f"{name}.jpg"), np.full((54, 100, 3), 100+i, np.uint8))
        out = self.root / "extra.jsonl"
        summary = cblprd.prepare(root, self.root, out, 1, 3912)
        self.assertEqual(summary["counts"], {"新能源小型车": 1, "双层黄牌": 1})
        for line in out.read_text().splitlines():
            row = json.loads(line)
            self.assertEqual((row["schema"], row["kind"], row["split"]), ("plate/v1", "crop", "train"))
            self.assertIsNone(row["plates"][0]["corners"])
        samples = list(cblprd.samples(root, out))
        self.assertEqual([sample.read((160, 64)).shape for sample in samples], [(64, 160, 3)]*2)
        self.assertEqual({COLORS[sample.color] for sample in samples}, {"绿", "黄"})
        self.assertEqual(len(list(crops(self.root, "test"))), 1)
        (root / "train.txt").write_text("../train/photo.png 京B00001 普通蓝牌\n")
        with self.assertRaisesRegex(ValueError, "local image"):
            cblprd.prepare(root, self.root, self.root / "unsafe.jsonl", 1, 3912)

    def test_changed_split_or_model(self):
        run = self.root / "experiment"
        (run / "models").mkdir(parents=True)
        (run / "models/recog_clearlpr.onnx").write_bytes(b"changed")
        meta = {"data": audit(self.root), "artifacts": {"recog_clearlpr.onnx": "bad"}}
        (run / "run.json").write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "Split changed"):
            evaluate(run, self.root, {})
        with self.assertRaisesRegex(ValueError, "Changed model"):
            evaluate(run, self.root, meta["data"])


class ModelTests(unittest.TestCase):
    def test_upstream_recognition_weights(self):
        for filename, owner in (("recog_clearlpr.pt", "SunlifeV"), ("recog_cnn_ctc.pt", "we0091234")):
            source = json.loads((MODELS / "reference" / owner / "source.json").read_bytes())
            self.assertEqual(file_sha256(MODELS / "reference" / owner / filename), source["checkpoint_sha256"])

    @torch.no_grad()
    def test_original_clearlpr_ref_readout(self):
        import onnxruntime as ort

        model = ClearLPR.restore(CLEARLPR_WEIGHTS)
        image = torch.rand(1, 3, 64, 160, generator=torch.Generator().manual_seed(3912)) * 2 - 1
        reference = MODELS / "reference/SunlifeV/recog_clearlpr_ref.onnx"
        session = ort.InferenceSession(str(reference), providers=["CPUExecutionProvider"])
        expected = session.run(None, {session.get_inputs()[0].name: image.numpy()})[0]
        logits, _ = model(image)
        original = ClearLPRReference.restore(CLEARLPR_WEIGHTS)
        self.assertFalse(hasattr(original, "color"))
        torch.testing.assert_close(original(image), logits)
        # The upstream ONNX folds normalized classifier weights into a linear layer
        # and omits normalization of each input slot, preserving the argmax.
        slots = model.spatial.slot_context(model.extract(image)[0])
        np.testing.assert_allclose((logits * slots.norm(dim=-1, keepdim=True)).numpy(), expected,
                                   rtol=2e-4, atol=1e-3)
        np.testing.assert_array_equal(logits.argmax(-1).numpy(), expected.argmax(-1))
        with patch("torch.load", return_value={"model": {}, "vocab_chars": []}):
            with self.assertRaisesRegex(ValueError, "alphabet"):
                ClearLPR.restore(CLEARLPR_WEIGHTS)

    def test_retry_stops_after_first_success(self):
        detector = Mock()
        detector.detect.side_effect = [[], ["box"]]
        self.assertEqual(Detector.retry(detector, None), ["box"])
        self.assertEqual([c.kwargs["long_side"] for c in detector.detect.call_args_list], [384, 960])
        detector.detect.side_effect = [["box"]]
        self.assertEqual(Detector.retry(detector, None), ["box"])

    def test_clearlpr_predicts_characters_and_color_in_one_pass(self):
        model = ClearLPR.restore(CLEARLPR_WEIGHTS)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1_162_790)
        with torch.inference_mode():
            characters, colors = model(torch.zeros(2, 3, 64, 160))
        self.assertEqual(characters.shape, (2, 8, len(ALPHABET)))
        self.assertEqual(colors.shape, (2, len(COLORS)))

    def test_wide_clearlpr(self):
        model = ClearLPR.restore(CLEARLPR_WEIGHTS)
        slots = torch.randn(3, 8, 128)
        original = model.spatial(slots).detach()
        widen_context(model, 1024)
        self.assertFalse(model.spatial.slot_context.training)
        widened = model.spatial(slots)
        torch.testing.assert_close(original, widened, atol=1e-5, rtol=1e-5)
        widened.mean().backward()
        new_columns = model.spatial.slot_context.conv2.conv.weight.grad[:, 128:]
        self.assertGreater(new_columns.abs().sum().item(), 0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "wide.pt"
            torch.save(model.state_dict(), path)
            torch.testing.assert_close(widened, ClearLPR.restore(path).spatial(slots))
        with self.assertRaises(ValueError):
            widen_context(model, 128)

    def test_recognition_labels_handle_padding_and_repeats(self):
        numbers = ["粤B88888", "皖AD12345"]
        indices = targets(numbers)
        self.assertEqual(indices.shape, (2, 8))
        scores = torch.nn.functional.one_hot(indices, len(ALPHABET)).numpy()
        self.assertEqual(decode(scores).tolist(), numbers)

    def test_color_loss_only_uses_known_colors(self):
        chars = torch.zeros(2, len(ALPHABET), requires_grad=True)
        colors = torch.zeros(2, len(COLORS), requires_grad=True)
        loss = joint_loss(chars, torch.tensor([1, 2]), chars.detach(), colors,
                          torch.tensor([1, -1]), torch.ones(len(COLORS)))
        loss.backward()
        self.assertTrue((chars.grad.abs().sum(dim=1) > 0).all())
        self.assertGreater(colors.grad[0].abs().sum().item(), 0)
        self.assertEqual(colors.grad[1].abs().sum().item(), 0)

    def test_missing_supervision(self):
        logits = torch.tensor([[0., 1.]], requires_grad=True)
        y = torch.tensor([1])
        loss = joint_loss(logits, y, torch.tensor([[2., 0.]]), torch.zeros((1, 5)),
                          torch.tensor([-1]), torch.ones(5))
        self.assertAlmostEqual(loss.item(), torch.nn.functional.cross_entropy(logits, y).item())
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    @torch.no_grad()
    def test_clearlpr_export(self):
        from training.recognition.export import export

        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp)
            with self.assertRaisesRegex(ValueError, "no colour head"):
                export(CLEARLPR_WEIGHTS, models, recognizer="clearlpr")
            model = ClearLPR.restore(CLEARLPR_WEIGHTS)
            checkpoint = models / "joint.pt"
            torch.save(model.state_dict(), checkpoint)
            export(checkpoint, models, recognizer="clearlpr")
            recognition = RecognitionModel(models)
            self.assertEqual(recognition.path.name, "recog_clearlpr.onnx")
            self.assertEqual(recognition.recognizer, "clearlpr")
            crop = np.random.default_rng(42).integers(0, 256, (64, 160, 3), dtype=np.uint8)
            number, color, _ = recognition.read(crop)
            rgb = torch.from_numpy(crop[:, :, ::-1].copy()).permute(2, 0, 1)
            chars, colors = model(rgb[None].float() / 127.5 - 1)
            expected = "".join(ALPHABET[i] for i in chars[0].argmax(1).tolist() if i)
            self.assertEqual((number, color), (expected, COLORS[colors.argmax().item()]))
            meta = json.loads((models / "interface.json").read_text())
            meta["color_order"] = []
            (models / "interface.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "incompatible"):
                RecognitionModel(models)
