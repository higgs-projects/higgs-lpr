"""CPU checks for matched province ablations, phase gating and reporting."""

import csv
import fcntl
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from experiments.ocr.scoring import COLUMNS, PrefixMetrics
from experiments.ocr.spatial_attention.ablation import BEST, load
from experiments.ocr.spatial_attention.province import study, train
from experiments.ocr.spatial_attention.province.queue import FINISHED, ready
from experiments.ocr.spatial_attention.province.report import render, result_path
from experiments.ocr.spatial_attention.province.study import PREVIOUS, select_control
from training import ALPHABET, PROVINCES, file_sha256
from training.artifacts import write_json
from training.benchmark import record
from training.recognition.spatial_attention.net import SpatialAttention
from training.sampling.augmentation import jitter_crops


class ProvinceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "study"
        self.root.mkdir()

    def test_hard_mining_ignores_special_labels_and_nonprovinces(self):
        logits = torch.zeros(3, 8, len(ALPHABET))
        logits[:, 0, 4] = 2
        logits[:, 0, -1] = 100
        logits[2, 0, 1] = 5
        logits.requires_grad_()
        aux = torch.zeros(3, len(PROVINCES), requires_grad=True)
        ce, hard = train.prefix_losses(logits, torch.tensor([1, ALPHABET.index("警"), 1]), aux)
        self.assertAlmostEqual(ce.item(), np.log(len(PROVINCES)), places=5)
        self.assertEqual(hard.item(), 1.5)
        (ce + hard).backward()
        self.assertEqual(torch.nonzero(logits.grad).tolist(), [[0, 0, 1], [0, 0, 4]])
        self.assertEqual(logits.grad[0, 0, 1].item(), -0.5)
        self.assertEqual(logits.grad[0, 0, 4].item(), 0.5)
        self.assertFalse(aux.grad[1].any())
        self.assertTrue(
            all(x.item() == 0 for x in train.prefix_losses(logits, torch.zeros(3, dtype=torch.long), aux))
        )

    def test_augmented_pixels_are_reproducible_and_private(self):
        images = np.random.default_rng(1).integers(256, size=(6, 64, 160, 3), dtype=np.uint8)
        images.flags.writeable = False

        def transform(epoch, p=1):
            return jitter_crops(
                images, np.random.default_rng([3912, epoch]), **dict(train.CROP["jitter"], probability=p)
            )

        self.assertIs(transform(1, 0), images)
        np.testing.assert_array_equal(transform(1), transform(1))
        self.assertFalse(np.array_equal(transform(1), images))
        self.assertFalse(np.array_equal(transform(1), transform(2)))

    def test_joint_resume_matches_uninterrupted_and_export_excludes_auxiliary(self):
        cache = self.root
        (cache / "sampling").mkdir()
        epochs = []
        for epoch in (1, 2):
            path = cache / f"sampling/{epoch}.npy"
            np.save(path, np.array([1, 0]))
            epochs.append(dict(sha256=file_sha256(path)))
        write_json(cache / "run.json", dict(sampling=dict(real=2, synthetic=0, epochs=epochs)))
        args = SimpleNamespace(recognition_epochs=2, recognition_batch=2, recognition_device="cpu", seed=3912)
        index = dict(
            split=np.array(["train", "dev", "train", "val"]),
            numbers=np.array(["粤A12345", "皖A11223"] * 2),
            sources=np.array(["x"] * 4),
        )
        rgb = np.random.default_rng(0).integers(256, size=(4, 64, 160, 3), dtype=np.uint8)
        quality = {"dark": np.ones(4, dtype=bool)}

        def fit(folder):
            folder.mkdir(exist_ok=True)
            torch.manual_seed(3912)
            model = SpatialAttention()
            train.train_arm(
                args, cache, folder, model, "last", "combined", index, quality, rgb, index["numbers"][[1, 3]]
            )
            self.assertEqual(set(load(folder / BEST)), set(model.state_dict()))
            return load(folder / "last.pt")

        expected = fit(cache / "complete")
        resumed = cache / "resume"
        with patch.object(train, "epoch_order", side_effect=[np.array([1, 0]), InterruptedError()]):
            with self.assertRaises(InterruptedError):
                fit(resumed)
        actual = fit(resumed)
        self.assertIsNotNone(actual["head"])
        for part in ("model", "head"):
            for key, tensor in actual[part].items():
                self.assertTrue(torch.equal(tensor, expected[part][key]), key)
        self.assertEqual(actual["report"]["selected"], expected["report"]["selected"])

    def test_gate_requires_final_success_and_released_lock(self):
        log = self.root / "queue.log"
        self.assertFalse(ready(self.root))
        with (self.root / "queue.lock").open("a") as lock:
            log.write_text(FINISHED + "\nexit=0 now\n")
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.assertFalse(ready(self.root))
        self.assertTrue(ready(self.root))
        for message in ("exit=1 now", "Training more", "Evaluating spatial-03-full"):
            log.write_text(FINISHED + "\n" + message + "\n")
            self.assertFalse(ready(self.root))

    def test_missing_final_assessment_stops_before_mps(self):
        meta = {"sampling": {"epochs": [], "covered": 2}, "data": {}}
        spec = dict(split="test", index_sha256="abc", geometry="corners", ptn_sha256=None)

        def protocol(args, source, meta):
            if source == "internal":
                return dict(test={}, rectification=dict(mode="scene", scene_manifests={}))
            return spec

        def observation(path, source, reference=False):
            if path.name == "previous-full" and source == "internal":
                raise FileNotFoundError("missing full/test.json")
            identity = ({}, "scene", {}) if source == "internal" else tuple(spec.values())
            return (identity, 2), dict(plates=2, exact=1)

        with (
            patch.object(study, "plan", return_value=(meta, None, None)),
            patch.object(study, "settings"),
            patch.object(study, "check_data", return_value={}),
            patch.object(study, "select_control", return_value=("full", {})),
            patch.object(study, "protocol", side_effect=protocol),
            patch.object(study, "observation", side_effect=observation) as calls,
            patch.object(study, "initialize") as initialize,
            self.assertRaises(FileNotFoundError),
        ):
            study.execute(
                self.root, self.root / "previous", self.root / "reference", "queue", lambda *a, **kw: None
            )
        self.assertEqual(calls.call_count, 24)
        initialize.assert_not_called()

    def test_control_requires_every_epoch_and_uses_validation_only(self):
        paths = {name: self.root / name for name in PREVIOUS}
        for name, run in paths.items():
            (run / "recognition").mkdir(parents=True)
            row = dict(epoch=1, trained=20, score=0.9 if name == "last" else 0.8)
            write_json(run / "recognition/validation.json", dict(epochs=[row], arm=name, selected=1))
        self.assertEqual(select_control(paths, [dict(draws=20)])[0], "last")
        with self.assertRaises(ValueError):
            select_control(paths, [dict(draws=20)] * 2)

    def test_confusion_rows_include_unknown_empty_and_invalid_crops(self):
        meter = PrefixMetrics()
        meter.plates.update("京" * 5 + "粤")
        for guess in ("京A12345", "冀A12345", "A12345", ""):
            record(Counter(), "京A12345", guess, ALPHABET, meter)
        data = meter.report()
        self.assertEqual(data["province_accuracy"], 1 / 6)
        self.assertEqual(data["prefix_macro_accuracy"], 0.1)
        row = data["confusion"]["rows"]["京"]
        self.assertEqual([row[COLUMNS.index(k)] for k in ("京", "冀", "其他", "空读", "无有效裁图")], [1] * 5)
        for name, exact in (("ClearLPR", 0), ("last", 1), ("combined", 1)):
            path = result_path(self.root, name, "internal")
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, dict(**data, limited=False, total=dict(plates=6, exact=exact)))
        summary = render(self.root, "last")["internal"]["combined"]
        self.assertAlmostEqual(summary["vs_ClearLPR_pp"], 100 / 6)
        self.assertEqual(summary["vs_last_pp"], 0)
        self.assertEqual(summary["need_995"], 5)
        with (self.root / "matrices/internal/combined.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        self.assertEqual(len(rows), len(PROVINCES) + 1)
        self.assertEqual(rows[0][1:], COLUMNS)


if __name__ == "__main__":
    unittest.main()
