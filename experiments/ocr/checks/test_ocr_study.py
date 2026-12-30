"""Offline checks for the cross-architecture A-F study. No MPS or actual runs."""

import fcntl
import tempfile
import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from experiments.ocr import ARMS, NETWORKS, SOURCES, evaluation, study
from experiments.ocr import paired as train
from experiments.ocr.queue import ready
from experiments.ocr.recipe import main as export_recipe
from experiments.ocr.recipe import paired_recipes, resolve
from experiments.ocr.report import HISTORY, render
from experiments.ocr.scoring import COLUMNS
from training import PROVINCES, file_sha256
from training.artifacts import write_json
from training.recognition.cnn_ctc.net import CNNCTC
from training.sampling import orders, sampler, scene
from training.sampling.augmentation import view
from training.sampling.recipe import load_recipe


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "study"
        self.root.mkdir()
        self.config = tomllib.loads((study.HERE / "study.toml").read_text())
        self.base = load_recipe(self.config["training"]["recipe"])
        self.arms = paired_recipes(self.base, self.config["arms"])

    def test_paired_recipe_composition(self):
        self.assertEqual(tuple(self.arms), ARMS)
        for key, policy in self.arms.items():
            self.assertEqual(policy["dataset"], self.base["dataset"])
            self.assertEqual(policy["sampling"]["max_province_share"], 0.1 if key in "BCF" else 0.3)
            self.assertEqual("deformation" in policy, key in "DF")
            self.assertEqual("special" in policy, key in "EF")
            self.assertEqual("scene" in policy, key in "CF")
        self.assertEqual(self.arms["F"]["deformation"], self.arms["D"]["deformation"])
        self.assertEqual(self.arms["F"]["scene"], self.arms["C"]["scene"])
        self.assertEqual(self.arms["F"]["special"], self.arms["E"]["special"])
        self.assertEqual(len(self.arms["F"]["files"]), 5)
        self.assertEqual(self.base["sampling"]["max_province_share"], 0.3)

    def test_export_frozen_arm_as_standalone_recipe(self):
        plan = self.root / "plan.json"
        output = self.root / "policy.toml"
        policy = self.arms["F"]
        policy["scene"]["fraction"] = 0.37
        write_json(plan, {"recipes": {"F": policy}})
        argv = ["recipe", "--plan", str(plan), "--arm", "F", "--output", str(output)]
        with patch("sys.argv", argv):
            export_recipe()
        recipe = load_recipe(str(output))
        self.assertEqual(
            {k: v for k, v in recipe.items() if k not in ("path", "sha256")},
            {k: v for k, v in policy.items() if k not in ("files", "name")},
        )

    def test_reject_incompatible_or_recursive_recipes(self):
        (self.root / "first.toml").write_text('include = ["next"]')
        for text in (
            'include = ["first"]',
            'include = ["../bad"]',
            "[scene]\nfraction = 2",
            '[dataset]\nsources = ["test"]',
            "[sampling]\nsamples_per_epoch = 1",
        ):
            (self.root / "next.toml").write_text(text)
            with self.subTest(text=text), self.assertRaises(ValueError):
                resolve("first", self.root)
        with self.assertRaises(ValueError):
            paired_recipes(load_recipe("mixed_cblprd"), self.config["arms"])

    def test_gate_requires_status_and_free_lock(self):
        with (self.root / "queue.lock").open("a") as lock:
            for state in ("waiting", "training", "evaluating", "failed"):
                write_json(self.root / "status.json", dict(state=state))
                self.assertFalse(ready(self.root))
            write_json(self.root / "status.json", dict(state="complete"))
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.assertFalse(ready(self.root))
        self.assertTrue(ready(self.root))

    def test_all_predecessor_results_required(self):
        previous = self.root.parent / "previous"
        previous.mkdir()
        meta = {
            "study": {
                "previous": "earlier",
                "arms": {k[3:]: {} for k in HISTORY["spatial_attention"] if k.startswith("04-")},
            },
            "sampling": {"epochs": [{}]},
        }
        for name in ("plan", "run"):
            write_json(previous / f"{name}.json", meta)
        digest = file_sha256(previous / "plan.json")
        base = dict(sha256=digest, spec={}, plates=2, exact=1)
        plan = {"baselines": {"spatial_attention": {"A": dict.fromkeys(SOURCES, base)}}}
        calls = []

        def read(path):
            if path.name in ("plan.json", "run.json"):
                return meta
            if path.name == "validation.json":
                return dict(epochs=[{}], selected=1)
            calls.append(path)
            if len(calls) == 8 * len(SOURCES):
                raise FileNotFoundError("last evaluation missing")
            return dict(limited=False, recognition_sha256=digest, total=dict(plates=2, exact=1))

        with (
            patch.object(study, "read", side_effect=read),
            patch.object(study, "recognizer", return_value=SimpleNamespace(path=previous / "plan.json")),
        ):
            with self.assertRaises(FileNotFoundError):
                study.verify_previous(self.root, previous, plan)
        self.assertEqual(len(set(calls)), 8 * len(SOURCES))

    def test_same_provinces_and_coverage_despite_replacements(self):
        numbers = np.array(["桂A12345", "桂A1234警", "皖A12345", "皖A1234学"])
        sampler = scene.Sampler(numbers, np.array(["x", "y"] * 2), np.array([0, 1] * 2), "警挂学", 8)
        order = np.array([0, 1, 2, 3, 0, 2])
        free = scene.adjustable(order, np.zeros(4, dtype=bool))
        self.assertEqual(free.tolist(), [False] * 4 + [True] * 2)
        rare = sampler.adjust(order, free, np.random.default_rng(1))
        self.assertEqual(rare.tolist(), [0, 1, 2, 3, 1, 3])
        adjusted = sampler.adjust(order, free, np.random.default_rng(2), fraction=1)
        np.testing.assert_array_equal(adjusted[:4], order[:4])
        np.testing.assert_array_equal(sampler.prefix[adjusted], sampler.prefix[order])

    def test_full_order_pipeline(self):
        old = self.root.parent / "previous"
        (old / "sampling").mkdir(parents=True)
        cfg = dict(
            strategy="province_balanced", samples_per_epoch=8, max_extra_per_number=8, max_province_share=0.75
        )
        numbers = np.array([p + f"A{i:05}" for i, p in enumerate("皖皖皖皖皖皖桂桂桂桂")])
        epochs = []
        for e in (1, 2, 3):
            p = old / f"sampling/{e}.npy"
            np.save(p, np.roll(np.arange(10), e * 2)[:8])
            epochs.append(dict(sha256=file_sha256(p)))
        write_json(old / "run.json", dict(sampling=dict(real=10, synthetic=0, epochs=epochs)))
        base = dict(sampling=cfg, dataset={"task": "recognition", "seed": 8})
        policies = paired_recipes(base, self.config["arms"])
        for policy in policies.values():
            if policy["sampling"] != cfg:
                policy["sampling"]["max_province_share"] = 0.5
        info = orders.make_orders(
            self.root,
            old,
            numbers,
            np.array(["x", "y"] * 5),
            np.zeros(10, dtype=int),
            base,
            policies,
            3,
        )
        for arm in ARMS:
            seen = set()
            for row in info[arm]:
                ids = np.load(self.root / f"sampling/{arm}/{row['epoch']}.npy")
                seen.update(ids)
                if arm in "BCF":
                    self.assertEqual(row["prefixes"]["皖"], 4)
                if arm == "D":
                    self.assertEqual(row["sha256"], epochs[row["epoch"] - 1]["sha256"])
            self.assertEqual(len(seen), 10)

        # Standalone F must produce the same sequence without prior runs or paired caches.
        policy = policies["F"]
        adjuster = scene.Sampler(
            numbers,
            np.array(["x", "y"] * 5),
            np.zeros(10, dtype=int),
            policy["special"]["characters"],
            cfg["max_extra_per_number"],
        )
        standalone = sampler.plan_orders(
            numbers,
            len(numbers),
            {"皖": 6, "桂": 4},
            np.zeros(10, dtype=bool),
            policy,
            8,
            range(1, 4),
            self.root.parent / "standalone",
            adjuster=adjuster,
        )
        self.assertEqual([r["sha256"] for r in standalone], [r["sha256"] for r in info["F"]])

    def test_reproducible_local_views_never_mutate_input(self):
        for h, w in ((48, 168), (64, 160)):
            image = np.random.default_rng(0).integers(256, size=(h, w, 3), dtype=np.uint8)
            image.flags.writeable = False
            for i in (0, 1, 2):
                a = view(image, i, np.random.default_rng(3912), **self.arms["D"]["deformation"])
                b = view(image, i, np.random.default_rng(3912), **self.arms["D"]["deformation"])
                np.testing.assert_array_equal(a, b)
                self.assertEqual(np.array_equal(image, a), i == 0)

    def test_epoch_resume_has_same_parameters(self):
        root = self.root
        checkpoint = root / "base.pt"
        CNNCTC().save(checkpoint)
        args = SimpleNamespace(
            seed=3912,
            recognizer="cnn_ctc",
            study_optimizer=tomllib.loads((study.HERE / "cnn_ctc/study.toml").read_text())["optimizer"],
            recognition_device="cpu",
            recognition_weights=checkpoint,
            recognition_epochs=2,
            recognition_batch=2,
        )
        data = (
            np.random.default_rng(3).integers(256, size=(4, 48, 168, 3), dtype=np.uint8),
            np.array(["桂A12345", "皖A12345"] * 2),
            np.array([0, 1, 0, 1]),
        )
        (root / "sampling/F").mkdir(parents=True)
        orders = []
        for epoch in (1, 2):
            path = root / f"sampling/F/{epoch}.npy"
            np.save(path, np.array([0, 1]))
            orders.append(dict(epoch=epoch, draws=2, sha256=file_sha256(path)))

        def fit(name):
            run = root / name
            (run / "recognition").mkdir(exist_ok=True, parents=True)
            write_json(run / "run.json", {})
            return train.train_epochs(
                args, root, run, None, "F", data, orders, 2, deformation=self.arms["F"]["deformation"]
            )

        expected = fit("full")
        train_epoch = train.train_epoch

        def interrupt(*args):
            if args[-1] == 2:
                raise InterruptedError
            return train_epoch(*args)

        with patch.object(train, "train_epoch", side_effect=interrupt):
            with self.assertRaises(InterruptedError):
                fit("resume")
        resumed = fit("resume")
        actual = train.load(root / "resume/recognition/last.pt")["model"]
        for k, v in train.load(root / "full/recognition/last.pt")["model"].items():
            self.assertTrue(torch.equal(v, actual[k]), k)
            self.assertTrue(torch.equal(expected.state_dict()[k], resumed.state_dict()[k]), k)

    def test_matrix_counts_and_independent_baselines(self):
        matrix = {p: [0] * len(COLUMNS) for p in PROVINCES}
        matrix["桂"][COLUMNS.index("皖")] = 1
        matrix["桂"][COLUMNS.index("桂")] = 199
        for net in NETWORKS:
            for name, correct in (("A", 180), ("B", 199)):
                row = dict(
                    task="annotated_crop_ocr",
                    limited=False,
                    recognition_sha256="stub",
                    total=dict(plates=200, exact=correct),
                    province_plates=200,
                    province_accuracy=0.995,
                    prefix_macro_accuracy=0.995,
                    provinces={
                        "桂": dict(
                            plates=200,
                            prefix_correct=199,
                            exact=correct,
                            prefix_accuracy=0.995,
                            plate_accuracy=correct / 200,
                        )
                    },
                    confusion=dict(columns=COLUMNS, rows=matrix),
                )
                path = evaluation.destination(self.root, net, name, "crpd")
                path.parent.mkdir(parents=True, exist_ok=True)
                write_json(path, row)
        report = render(self.root)["crpd"]
        for net in NETWORKS:
            self.assertEqual(report[net]["B"]["need_995"], 0)
            self.assertAlmostEqual(report[net]["B"]["changes_pp"]["A"]["accuracy"], 9.5)
            self.assertTrue((self.root / f"matrices/crpd/{net}/B.csv").exists())


if __name__ == "__main__":
    unittest.main()
