"""The queue exports standalone profiles and compares scored partitions."""

import shutil
import tomllib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.ocr.compare import report
from experiments.ocr.study import STUDY, export, recipe
from training.artifacts import write_json
from training.cli import parse_args
from training.formal import load_profile, resolve
from training.sampling.recipe import validate_recipe


class TestStudy(unittest.TestCase):
    def test_plan(self):
        additions = {
            "A": set(),
            "B": set(),
            "C": {"province_color"},
            "D": {"photometric"},
            "E": {"jitter"},
            "F": {"blur", "lighting", "noise_sharpen"},
        }
        additions["G"] = set.union(*additions.values())
        self.assertEqual(list(STUDY["arms"]), list(additions))
        for arm, enabled in additions.items():
            data = tomllib.loads(recipe(arm))
            validate_recipe(data)
            base = {"dataset", "sampling"}
            if arm != "A":
                base.update(("synthetic", "stages"))
                self.assertEqual(data["synthetic"]["samples_per_epoch"], 131072)
            self.assertEqual(data.keys(), base | enabled)
            self.assertEqual(data["sampling"]["samples_per_epoch"], 262144)

    def test_promote_without_study(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for model in STUDY["models"]:
                for arm in STUDY["arms"]:
                    path = export(model, arm, root / f"{model}-{arm}")
                    trial, _ = load_profile(path, "trial", root)
                    moved = root / "promoted"
                    path.parent.rename(moved)
                    opts = parse_args(
                        ["formal", "--profile", str(moved / path.name), "--run", "formal", "--plan"]
                    )
                    formal, _ = resolve(opts, root)
                    self.assertEqual(formal.recipe.pop("path"), str((moved / "recipe.toml").resolve()))
                    trial.recipe.pop("path")
                    del formal.formal
                    formal.run = trial.run
                    self.assertEqual(vars(formal), vars(trial))
                    self.assertEqual(formal.full_network, model == "clearlpr")
                    self.assertEqual(formal.learning_rate, 3e-5 if model == "clearlpr" else 1e-4)
                    self.assertTrue(formal.prefer_earlier)
                    shutil.rmtree(moved)

    def test_refuse_changed_config(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            export("clearlpr", "C", folder)
            with self.assertRaises(ValueError):
                export("clearlpr", "G", folder)

    def test_paired_reports(self):
        import csv

        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            for arm, score in zip("ABC", [70, 75, 80], strict=True):
                dst = output / f"cnn_ctc-{arm}/scores/custom.json"
                dst.parent.mkdir(parents=True)
                row = [
                    "汇总",
                    "全部",
                    100,
                    0,
                    70,
                    70,
                    score,
                    score - 70,
                    score - 70,
                    0,
                    100,
                    70,
                    score,
                    0,
                    "",
                    "",
                ]
                write_json(
                    dst,
                    dict(
                        model="cnn_ctc",
                        index="abc",
                        weights=["ref", arm],
                        metrics=[row],
                        confusion=[],
                    ),
                )
            report(output, STUDY["arms"])
            with (output / "metrics.csv").open(encoding="utf-8-sig") as f:
                result = list(csv.reader(f))
            self.assertEqual(result[-1][-3:], ["B", "5", "5"])
            self.assertEqual(result[2][-3:], ["A", "5", "5"])
