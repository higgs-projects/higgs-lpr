"""Training identities, supplementary validation and gradient boundaries."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments.ocr.spatial_attention.ablation import BEST, load
from experiments.ocr.spatial_attention.vision.metrics import measure
from experiments.ocr.spatial_attention.vision.train import (
    ARMS,
    logits,
    optimizer_for,
    train_arm,
    validation_rows,
)
from training import file_sha256
from training.artifacts import write_json
from training.recognition.spatial_attention.net import SpatialAttention
from training.sampling.cohort import partition, rotate_strata
from training.sampling.quality import quality_groups


class VisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_component_conflicts_and_order_independence(self):
        rows = [
            ("A", "1", ("crop1", "parent1")),
            ("A", "1", ("crop2", "parent2")),
            ("B", "2", ("crop3", "parent2")),
            ("C", "2", ("crop3", "parent3")),
            ("D", "2", ("crop4",)),
        ]
        for blocked in [({"B"}, set()), (set(), {"parent1"}), (set(), {"crop3"})]:
            result = partition(rows, 3912, blocked)
            self.assertEqual(list(result[:4]), ["excluded"] * 4)
            self.assertNotEqual(result[-1], "excluded")
        split = partition(rows, 3912, (set(), set()))
        self.assertEqual(len(set(split[:4])), 1)
        self.assertEqual(list(split), list(partition(rows[::-1], 3912, (set(), set()))[::-1]))

    def test_capped_source_length_rotation(self):
        rng = np.random.default_rng(3)
        covered = set()
        for epoch in range(1, 5):
            order = np.array([0, 1, 2, 4, 9, 9])
            rotate_strata(order, [np.arange(7), np.array([7, 8])], epoch, rng)
            self.assertEqual(list(order[4:]), [9, 9])
            self.assertTrue({7, 8} <= set(order))
            self.assertEqual(len(set(order[:4])), 4)
            covered.update(order.tolist())
        self.assertEqual(covered, set(range(10)))

    def test_training_thresholds_exclude_dev_and_unknown_width(self):
        features = np.array([[1, 1, 1, 100], [6, 6, 6, 200], [0, 0, 0, np.nan]])
        groups, limits = quality_groups(features, np.array(["x"] * 3), np.array([True, True, False]))
        self.assertEqual(limits["dark"]["x"], 2)
        self.assertEqual(list(groups["small"]), [True, False, False])

    def test_validation_gains_and_harm_are_paired(self):
        names = np.array(["皖A12345", "皖A11111", "粤AD12345", "粤A11111"])
        index = dict(
            split=np.array(["train", "val", "dev", "dev"]), numbers=names, sources=np.array(["x"] * 4)
        )
        rows = validation_rows(index)
        quality = {"dark": np.ones(4, dtype=bool)}
        row = measure(
            index,
            quality,
            rows,
            np.array(["皖A11111", "粤AD12345", "粤A1111"]),
            np.array(["皖A11111", "粤A12345", "粤A11111"]),
        )
        self.assertEqual((row["dev"]["fixed"], row["dev"]["regressed"]), (1, 1))
        self.assertEqual(row["dev"]["sequence"]["lost_repeat"], 1)
        self.assertAlmostEqual(row["score"], 0.75)

    def test_only_declared_layers_change(self):
        for arm in ARMS:
            model = SpatialAttention()
            optimizer = optimizer_for(model, arm)
            old = {k: v.clone() for k, v in model.state_dict().items()}
            batch = np.zeros((2, 64, 160, 3), dtype=np.uint8)
            logits(model, batch).square().mean().backward()
            optimizer.step()
            changed = {k for k, v in model.state_dict().items() if not torch.equal(old[k], v)}
            for prefix, want in [
                ("trunk.1", arm == "full"),
                ("trunk.6", arm != "attention"),
                ("spatial.attn", True),
                ("spatial.classifier", arm == "full"),
                ("color", False),
            ]:
                self.assertEqual(any(k.startswith(prefix) for k in changed), want)
            self.assertFalse(any("running_" in k or "num_batches" in k for k in changed))

    def test_resume_and_held_out_indexing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "sampling").mkdir()
            order = root / "sampling/1.npy"
            np.save(order, np.array([1, 0]))
            write_json(
                root / "run.json",
                dict(sampling=dict(real=2, synthetic=0, epochs=[dict(sha256=file_sha256(order))])),
            )
            args = SimpleNamespace(recognition_epochs=1, recognition_device="cpu", recognition_batch=2)
            index = dict(
                split=np.array(["dev", "train", "val", "train"]),
                numbers=np.array(["皖A11223"] * 4),
                sources=np.array(["x"] * 4),
            )
            images = np.zeros((4, 64, 160, 3), dtype=np.uint8)
            model = SpatialAttention()
            for _ in range(2):
                train_arm(
                    args,
                    root,
                    root,
                    model,
                    "last",
                    index,
                    {"dark": np.ones(4, dtype=bool)},
                    images,
                    index["numbers"][:2],
                )
                self.assertEqual(load(root / "last.pt")["report"]["selected"], 1)
                self.assertTrue((root / BEST).exists())

    def test_queue_waits_for_completion_and_checks_all_protocols(self):
        from unittest.mock import patch

        from experiments.ocr.spatial_attention.vision import study as queue

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def finish(seconds):
                self.assertGreater(seconds, 0)
                (root / "queue.log").write_text("All SpatialAttention runs finished\n")

            with (
                patch.object(queue.time, "sleep", side_effect=finish) as waiting,
                patch.object(queue, "observation") as check,
            ):
                queue.wait_for(root)
                waiting.assert_called_once()
                self.assertEqual(check.call_count, 6 * 6)

    def test_cache_matches_input_and_excludes_conflicts(self):
        from unittest.mock import patch

        import cv2

        from experiments.ocr.spatial_attention.vision import cache
        from training.data.manifest import PlateSample

        image = np.full((64, 160, 3), [1, 2, 3], dtype=np.uint8)
        picture = cv2.imencode(".png", image)[1].tobytes()
        sample = PlateSample(picture, None, "皖A11223", -1)
        args = SimpleNamespace(
            tasks={"recognition": None},
            recipe={"dataset": {"sources": []}},
            scenes=None,
            rectification="scene",
            _source_samples=[sample],
        )
        index = dict(
            split=np.array(["train", "excluded", "dev", "val"]),
            numbers=np.array([sample.number] * 4),
            sources=np.array(["x"] * 4),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / "split.json", {})
            with (
                patch.object(cache, "rebuild"),
                patch.object(cache, "samples", side_effect=[[sample, sample], [sample]]),
            ):
                cache.build_cache(args, root, None, index)
            images = np.load(root / "rgb.npy")
            np.testing.assert_array_equal(images[0], image[:, :, ::-1])
            self.assertFalse(images[1].any())
            np.testing.assert_array_equal(images[3], images[0])
