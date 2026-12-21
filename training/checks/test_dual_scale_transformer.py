"""Checks for native views, trainable teacher, soft layout and train-only rivals."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

from training import ALPHABET, COLORS
from training.inference import rectify
from training.recognition import SPATIAL_ATTENTION_WEIGHTS, outcome
from training.recognition.dual_scale_transformer.data import Plates, augment, training_sets, views
from training.recognition.dual_scale_transformer.evaluate import evaluate, load_run
from training.recognition.dual_scale_transformer.focus import Focus, rivals
from training.recognition.dual_scale_transformer.layout import Layout
from training.recognition.dual_scale_transformer.net import DualScaleTransformer, Prediction
from training.recognition.dual_scale_transformer.train import groups
from training.recognition.labels import targets
from training.recognition.layers.color import class_weights, color_loss
from training.recognition.spatial_attention.net import SpatialAttention


class TeacherTests(unittest.TestCase):
    def test_teacher_initializes_without_the_color_head_and_requires_all_ocr_weights(self):
        state = torch.load(SPATIAL_ATTENTION_WEIGHTS, map_location="cpu", weights_only=True)
        visual = {key: value for key, value in state.items() if not key.startswith("color.")}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "visual.pt"
            torch.save(visual, path)
            model = DualScaleTransformer(initial=path, with_color=False)
            self.assertEqual(set(dict(model.named_children())), {"trunk", "spatial", "decoder"})
            self.assertEqual(sum(p.numel() for p in model.parameters()), 11_723_512)
            torch.testing.assert_close(model.spatial.classifier.weight, visual["spatial.classifier.weight"])
            del visual["spatial.classifier.weight"]
            torch.save(visual, path)
            with self.assertRaisesRegex(RuntimeError, "spatial.classifier.weight"):
                DualScaleTransformer(initial=path, with_color=False)

    def test_restore_keeps_legacy_teachers_ocr_only_and_rejects_partial_heads(self):
        baseline = DualScaleTransformer(with_color=False)
        with patch("torch.load", return_value=baseline.state_dict()):
            restored = DualScaleTransformer.restore("ocr.pt")
        self.assertIsNone(restored.color)
        damaged = {**baseline.state_dict(), "color.0.bias": torch.zeros(64)}
        with (
            patch("torch.load", return_value=damaged),
            self.assertRaisesRegex(RuntimeError, "color.0.weight"),
        ):
            DualScaleTransformer.restore("damaged.pt")

    def test_comparison_starts_with_identical_ocr_parameters(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(842)
            baseline = DualScaleTransformer(initial=SPATIAL_ATTENTION_WEIGHTS, with_color=False).state_dict()
            torch.manual_seed(842)
            joint = DualScaleTransformer(initial=SPATIAL_ATTENTION_WEIGHTS).state_dict()
        for key, value in baseline.items():
            torch.testing.assert_close(joint[key], value, atol=0, rtol=0)

    def test_convolution_fusion_preserves_both_resolutions(self):
        previous = SpatialAttention.restore(SPATIAL_ATTENTION_WEIGHTS)
        large = DualScaleTransformer(initial=SPATIAL_ATTENTION_WEIGHTS).eval()
        with torch.no_grad():
            for width, height in ((160, 64), (320, 128)):
                x = torch.rand(1, 3, height, width) * 2 - 1
                torch.testing.assert_close(large.trunk(x), previous.trunk(x), atol=2e-4, rtol=2e-4)
            small = torch.rand(1, 3, 64, 160) * 2 - 1
            torch.testing.assert_close(large(small, x).colors, previous(small)[1], atol=2e-4, rtol=2e-4)

    def test_all_stages_train_and_both_views_affect_the_main_loss(self):
        model = DualScaleTransformer(initial=SPATIAL_ATTENTION_WEIGHTS)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 11_732_861)
        model.train()
        trainable = [p for layer, _ in groups(model) for p in layer.parameters()]
        self.assertEqual({id(p) for p in trainable}, {id(p) for p in model.parameters()})
        self.assertEqual(len(set(map(id, trainable))), len(trainable))
        self.assertTrue(all(p.requires_grad for p in trainable))
        small, large = [torch.randn(1, 3, h, w, requires_grad=True) for h, w in ((64, 160), (128, 320))]
        main, aux, colors = model(small, large)
        self.assertEqual(colors.shape, (1, len(COLORS)))
        self.assertEqual(main.shape, (1, 8, len(ALPHABET)))
        self.assertEqual(aux.shape, main.shape)
        signals = torch.autograd.grad(main.square().mean(), (small, large), retain_graph=True)
        for grad in signals:
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0)
        labels = torch.tensor([COLORS.index("绿")])
        loss = color_loss(colors, labels, class_weights(labels))
        self.assertGreater(torch.autograd.grad(loss, small, retain_graph=True)[0].abs().sum().item(), 0)
        (main.square().mean() + 0.35 * aux.square().mean() + 0.2 * loss).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable))
        for block in model.trunk:
            self.assertGreater(sum(p.grad.abs().sum().item() for p in block.parameters()), 0)

    def test_unlabelled_batch_skips_color_momentum_and_weight_decay(self):
        logits = torch.nn.Parameter(torch.randn(2, len(COLORS)))
        optimizer = torch.optim.AdamW([logits], weight_decay=0.1)
        labels = torch.tensor([1, -1])
        color_loss(logits, labels, class_weights(labels)).backward()
        self.assertEqual(logits.grad[1].abs().sum().item(), 0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        before = logits.detach().clone()
        missing = torch.full_like(labels, -1)
        loss = color_loss(logits, missing, class_weights(missing))
        self.assertEqual(loss.item(), 0)
        self.assertFalse(loss.requires_grad)
        optimizer.step()
        torch.testing.assert_close(logits, before, atol=0, rtol=0)

    def test_evaluation_uses_the_right_denominator_for_each_task(self):
        class PlatesForEvaluation:
            labels = targets(["京A12345", "粤B12345", "皖C12345", "浙D12345"]).numpy()
            colors = np.array([1, -1, 2, 3])

            def __len__(self):
                return len(self.labels)

            def batches(self, batch, device):
                yield np.arange(len(self)), None, None

        data = PlatesForEvaluation()
        chars = torch.nn.functional.one_hot(torch.tensor(data.labels[[0, 1, 2, 0]]), len(ALPHABET))
        colors = torch.nn.functional.one_hot(torch.tensor([1, 4, 0, 3]), len(COLORS))
        model = Mock(return_value=Prediction(chars, chars, colors))
        result = evaluate(model, data, 4, "cpu")
        self.assertEqual(result["exact"], 3 / 4)
        self.assertEqual(result["province_macro"], 3 / 4)
        self.assertEqual(result["provinces"]["浙"], {"plates": 1, "correct": 0})
        self.assertEqual(result["color_labels"], 3)
        self.assertEqual(result["color_accuracy"], 2 / 3)
        self.assertEqual(result["joint_accuracy"], 1 / 3)
        self.assertEqual(result["color_confusion"][2][0], 1)
        data.colors.fill(-1)
        result = evaluate(model, data, 4, "cpu")
        self.assertIsNone(result["color_accuracy"])
        self.assertIsNone(result["joint_accuracy"])
        model.color = None
        model.return_value = Prediction(chars, chars, None)
        self.assertNotIn("color_accuracy", evaluate(model, data, 4, "cpu"))

    def test_augmentation_is_seeded_and_does_not_write_to_the_cache(self):
        rng = np.random.default_rng(11)
        a, b = [rng.integers(0, 256, (h, w, 3), np.uint8) for h, w in ((64, 160), (128, 320))]
        original = a.copy(), b.copy()
        for seed in range(6):
            first = augment(a, b, np.random.default_rng(seed))
            second = augment(a, b, np.random.default_rng(seed))
            for one, two in zip(first, second, strict=True):
                np.testing.assert_array_equal(one, two)
        np.testing.assert_array_equal(a, original[0])
        np.testing.assert_array_equal(b, original[1])

    def test_soft_layout_changes_a_close_call_but_keeps_unseen_formats(self):
        labels = np.array([[ALPHABET.index(c) for c in "皖A12345#"]] * 10)
        layout = Layout.fit(labels)
        logits = np.full((2, 8, len(ALPHABET)), -12.0)
        for i, c in enumerate("浙B12345#"):
            logits[:, i, ALPHABET.index(c)] = 0
        logits[:, 2, ALPHABET.index("A")] = [0.1, 5.0]
        result = layout.read(logits)
        self.assertEqual(["".join(ALPHABET[i] for i in row) for row in result], ["浙B12345#", "浙BA2345#"])
        np.testing.assert_array_equal(layout.read(logits, weight=0), logits.argmax(-1))

    def test_competitor_excludes_the_target_even_when_correct(self):
        scores = np.array([[[1, 4, 2], [2, 5, 0]]], dtype=float)
        other, gap = rivals(scores, np.array([[1, 2]]))
        np.testing.assert_array_equal(other, [[2, 1]])
        np.testing.assert_array_equal(gap, [[2, -5]])
        self.assertEqual(scores[0, 1, 2], 0)
        with self.assertRaises(ValueError):
            rivals(scores * np.nan, np.array([[1, 2]]))

    def test_frequent_pairs_are_symmetric_and_exclude_blank(self):
        a, b = map(ALPHABET.index, "B8")
        labels = np.array([[a, 0]] * 6 + [[b, 0]] * 6)
        other = np.array([[b, a]] * 6 + [[a, b]] * 6)
        focus = Focus(labels, other, np.ones_like(labels))
        self.assertEqual(focus.summary["pairs"], {"B8": 12})
        self.assertEqual(focus.summary["frequent_slots"], 12)
        self.assertAlmostEqual(focus.weight.mean().item(), 1.0)
        self.assertGreater(focus.contrast[0, 0], focus.contrast[0, 1])

    def test_ambiguous_character_gets_a_stronger_gradient(self):
        labels = np.array([[1, 0]] * 3)
        other = np.array([[2, 1]] * 3)
        gaps = np.array([[-0.1, 3], [4, 3], [-7, 3]])
        focus = Focus(labels, other, gaps)
        main = torch.zeros(3, 2, 4, requires_grad=True)
        aux = torch.zeros_like(main, requires_grad=True)
        order = np.array([2, 0, 1])
        focus.loss(main, aux, torch.tensor(labels[order]).flatten(), order).backward()
        self.assertLess(main.grad[1, 0, 1], main.grad[2, 0, 1])
        self.assertGreater(main.grad[1, 0, 2], main.grad[1, 0, 3])
        self.assertTrue(torch.equal(main.grad[0], main.grad[2]))
        self.assertTrue(torch.all(aux.grad[:, 0, 1] < 0))

    def test_no_bonus_for_many_errors_but_all_samples_still_train(self):
        labels = np.array([[1, 2, 0], [1, 2, 3]])
        focus = Focus(labels, labels + 1, -np.ones_like(labels))
        self.assertFalse(focus.contrast.any())
        self.assertTrue((focus.weight > 0).all())
        self.assertGreater(focus.weight[1, 0], focus.weight[0, 0])

    def test_source_pixels_survive_only_in_the_large_view(self):
        source = np.random.default_rng(7).integers(0, 256, (128, 320, 3), dtype=np.uint8)
        q = np.float32([[0, 0], [319, 0], [319, 127], [0, 127]])
        lo, hi = views(source, q)
        np.testing.assert_array_equal(lo, rectify(source, q))
        np.testing.assert_array_equal(hi, source)
        self.assertFalse(np.array_equal(cv2.resize(lo, (320, 128)), hi))
        a, b = views(source, None)
        self.assertEqual(a.shape, (64, 160, 3))
        np.testing.assert_array_equal(b, source)

    def test_error_categories_are_exclusive(self):
        expected = "皖A11234"
        for guess, label in [
            (expected, "ok"),
            ("浙A11234", "prefix"),
            ("皖A11235", "single"),
            ("皖A112345", "length"),
            ("浙A11235", "multiple"),
        ]:
            self.assertEqual(outcome(expected, guess), label)

    def test_training_refuses_cross_split_repeats(self):
        train = SimpleNamespace(images={"a"}, numbers={"京A11111"})
        for val in (
            SimpleNamespace(images={"a"}, numbers={"京B22222"}),
            SimpleNamespace(images={"b"}, numbers={"京A11111"}),
        ):
            with patch("training.recognition.dual_scale_transformer.data.Plates", side_effect=[train, val]):
                with self.assertRaisesRegex(ValueError, "overlap"):
                    training_sets(None)

    def test_parent_must_use_the_same_training_and_validation_manifests(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "fit.json").write_text(json.dumps({"data": {"train": "old"}}))
            with self.assertRaisesRegex(ValueError, "different data protocol"):
                load_run(root, "cpu", {"train": "changed"})

    def test_multi_plate_batches_and_integrity(self):
        from training import file_sha256
        from training.data.manifest import audit, record, write_line

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, split in enumerate(("train", "val")):
                folder = root / split
                folder.mkdir()
                image = folder / "example.png"
                cv2.imwrite(str(image), np.full((48, 160, 3), 50 + i, dtype=np.uint8))
                plates = []
                for j in range(3):
                    x = 50 * j
                    plates.append(
                        dict(
                            number=f"京A12{i}3{j}",
                            color=[None, "绿", "蓝"][j],
                            double_row=False,
                            corners=[[x, 5], [x + 40, 5], [x + 40, 38], [x, 38]],
                        )
                    )
                with (folder / "labels.jsonl").open("x") as stream:
                    write_line(
                        stream,
                        record(
                            image.name, file_sha256(image), 160, 48, plates, split=split, source="fixture"
                        ),
                    )
            meta = root / "metadata"
            meta.mkdir()
            (meta / "dataset.json").write_text(
                json.dumps(dict(task="detector", splits=audit(root, splits=("train", "val"))))
            )
            data, _ = training_sets(root)
            np.testing.assert_array_equal(data.colors, [-1, COLORS.index("绿"), COLORS.index("蓝")])
            batches = list(data.batches(2, "cpu", np.random.default_rng(42)))
            self.assertEqual([len(x[0]) for x in batches], [2, 1])
            self.assertEqual(tuple(batches[0][2].shape), (2, 3, 128, 320))
            np.testing.assert_array_equal(np.sort(np.concatenate([x[0] for x in batches])), np.arange(3))
            (root / "train/example.png").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Scene changed"):
                data[0]
            with (root / "train/labels.jsonl").open("a") as stream:
                stream.write((root / "train/labels.jsonl").read_text())
            with self.assertRaises(ValueError):
                Plates(root, "train")
