"""A queued study can use only its original, complete sources."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiments.ocr import study_input
from experiments.ocr.snapshots import SnapshotOutput, bind_local_inputs, bind_saved_inputs, restore, run_saved
from experiments.ocr.sources import experiment_sources
from training import ROOT, file_sha256
from training.artifacts import write_json


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "run"
        self.root.mkdir()
        self.archive = self.root.parent / ".snapshots/run"

    def test_new_name_does_not_dispatch(self):
        with patch("experiments.ocr.snapshots.subprocess.run") as child:
            self.assertFalse(run_saved(self.root, self.root.parent / "previous", "queue"))
            child.assert_not_called()

    def test_live_and_frozen_studies_find_archived_inputs_without_aliases(self):
        output = self.root.parent
        archived = output / "baselines/previous"
        archived.mkdir(parents=True)
        for expected in (archived, output / "previous"):
            expected.mkdir(exist_ok=True)
            self.assertEqual(study_input(output, "previous"), expected)
            self.assertEqual(SnapshotOutput(output) / "previous", expected)
        self.assertEqual(study_input(output, "new"), output / "new")

    def test_replay_rejects_changed_baseline_recipe(self):
        output = self.root.parent
        saved = output / "baselines/control/recipe.toml"
        saved.parent.mkdir(parents=True)
        saved.write_text("changed")
        recipe = {"path": str(output / "mixed.toml"), "sha256": "0" * 64}
        with self.assertRaisesRegex(ValueError, "Missing original study recipe"):
            bind_saved_inputs(output, {"args": {"recipe": recipe}}, "vision")

    def test_vision_evaluation_child_loads_snapshot_and_publishes_to_original_run(self):
        files = {
            "recipes/__init__.py": "",
            "__init__.py": "from pathlib import Path\nOUTPUT = Path(__file__).parent / 'output'\n",
            "benchmark.py": "from . import OUTPUT\n(OUTPUT/'run'/'result').write_text('pinned')\n",
            "recognition/spatial_attention/vision/__main__.py": (
                "import subprocess, sys\n"
                "def main():\n"
                "    subprocess.run([sys.executable, '-B', '-m', 'training.benchmark'], check=True)\n"
            ),
        }
        source = {}
        for name, content in files.items():
            path = self.archive / "training" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
            source[name] = file_sha256(path)
        meta = dict(source=source, args=dict(recipe=dict(path=str(ROOT / "recipes/mixed.toml"))))
        for folder in (self.root, self.archive):
            write_json(folder / "run.json", meta)
        self.assertTrue(
            run_saved(self.root, self.root.parent / "previous", "queue", reference=self.root, vision=True)
        )
        self.assertEqual((self.root / "result").read_text(), "pinned")

    def test_province_queue_dispatches_pinned_study(self):
        from experiments.ocr.spatial_attention.province.queue import execute

        previous = self.root.parent / "previous"
        reference = self.root.parent / "reference"
        with patch("experiments.ocr.spatial_attention.province.queue.run_saved", return_value=True) as run:
            execute(self.root, previous, reference, "queue", self.fail)
            run.assert_called_once_with(self.root, previous, "queue", reference=reference)

    def test_studies_pin_their_dependencies_but_not_unrelated_tools(self):
        heads, vision, province, ocr = map(experiment_sources, ("heads", "vision", "province", "ocr"))
        self.assertLess(heads.items(), vision.items())
        self.assertLess(vision.items(), province.items())
        self.assertLess(province.items(), ocr.items())
        self.assertIn("spatial_attention/ablation.py", heads)
        self.assertIn("spatial_attention/vision/train.py", vision)
        self.assertIn("inputs.py", vision)
        self.assertIn("spatial_attention/province/train.py", province)
        self.assertIn("scoring.py", province)
        self.assertIn("recipe.py", province)
        self.assertIn("recipes/crop_jitter.toml", province)
        self.assertNotIn("recipes/combined.toml", province)
        self.assertIn("recipes/combined.toml", ocr)
        self.assertFalse(any(name.startswith("sampling/") for name in ocr))
        self.assertIn("paired.py", ocr)
        self.assertNotIn("svtr/diagnose.py", ocr)

    def test_replay_uses_only_pinned_recipe_files(self):
        name = "recipes/crop_jitter.toml"
        recipe = self.archive / "experiments/ocr" / name
        recipe.parent.mkdir(parents=True)
        recipe.write_text("# frozen recipe")
        meta = dict(
            experiment_source={name: file_sha256(recipe)},
            args={"recipe": {"path": str(ROOT / "recipes/mixed.toml")}},
        )
        for base in (self.root, self.archive):
            write_json(base / "plan.json", meta)
        target = self.root / "isolated"
        restore(self.root, target, "province")
        restored = target / "experiments/ocr" / name
        self.assertEqual(restored.read_text(), "# frozen recipe")
        self.assertFalse(restored.with_name("combined.toml").exists())
        recipe.write_text("# changed")
        with self.assertRaisesRegex(ValueError, "Changed study source"):
            restore(self.root, target, "province")

    def test_legacy_resolver_finds_recipes_inside_replay(self):
        name = "recipes/ablation/__init__.py"
        code = self.archive / "training" / name
        code.parent.mkdir(parents=True)
        code.write_text("# original resolver")
        meta = dict(
            source={name: file_sha256(code)},
            args={"recipe": {"path": str(ROOT / "recipes/mixed.toml")}},
        )
        for base in (self.root, self.archive):
            write_json(base / "plan.json", meta)
        target = self.root / "isolated"
        restore(self.root, target, "province")
        restored = target / "training/recipes/ablation/crop_jitter.toml"
        self.assertEqual(restored.resolve(), Path(__file__).parents[1] / "recipes/crop_jitter.toml")

    def test_pinned_files_only_and_changed_sources_fail(self):
        code = self.archive / "training/recipes/__init__.py"
        code.parent.mkdir(parents=True)
        code.write_text("# pinned")
        code.with_name("unlisted.py").write_text("# unrelated")
        name = "spatial_attention/vision/train.py"
        experiment = self.archive / "experiments/ocr" / name
        experiment.parent.mkdir(parents=True)
        experiment.write_text("# verified study")
        meta = dict(
            source={"recipes/__init__.py": file_sha256(code)},
            experiment_source={name: file_sha256(experiment)},
            args={"recipe": {"path": str(ROOT / "recipes/mixed.toml")}},
        )
        for folder in (self.root, self.archive):
            write_json(folder / "plan.json", meta)
        target = self.root / "isolated"
        restore(self.root, target, "province")
        self.assertEqual((target / "training/recipes/__init__.py").read_text(), "# pinned")
        self.assertFalse((target / "training/recipes/unlisted.py").exists())
        self.assertEqual((target / "experiments/ocr" / name).read_text(), "# verified study")
        experiment.write_text("# changed")
        with self.assertRaisesRegex(ValueError, "Changed study source"):
            restore(self.root, target, "province")
        experiment.write_text("# verified study")
        code.write_text("# changed")
        with self.assertRaisesRegex(ValueError, "Changed study source"):
            restore(self.root, target, "province")
        write_json(self.root / "plan.json", {})
        with self.assertRaisesRegex(ValueError, "Changed study manifest"):
            restore(self.root, target, "province")

    def test_relocated_sampler_keeps_logical_arguments_and_verifies_inputs(self):
        folder = self.root / "snapshot"
        folder.mkdir()
        index = folder / "index.jsonl"
        index.write_text("rows")
        live = self.root / "custom"
        args = SimpleNamespace(custom=live)
        inputs = dict(custom=str(live), frozen=str(folder), manifests={index.name: file_sha256(index)})
        sampler = SimpleNamespace(prepare=lambda a: a.custom)
        bind_local_inputs(sampler, inputs)
        self.assertEqual(sampler.prepare(args), folder)
        self.assertEqual(args.custom, live)
        index.write_text("changed")
        with self.assertRaisesRegex(ValueError, "archived local manifest"):
            bind_local_inputs(sampler, inputs)
