"""CLI, environment and TOML overrides for a standalone training set."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from training.cli import parse_args
from training.data.paths import settings


class PathTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.config = self.base / "data.toml"
        self.config.write_text(
            'root="library"\ndataset="custom"\n[splits]\ntrain="fit"\nval="dev"\n'
            f'test="{self.base / "exam"}"\n'
        )
        env = patch.dict(os.environ, {"PLATE_CONFIG": str(self.config)}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.cfg = settings()

    def test_priorities(self):
        self.assertEqual(self.cfg.dataset, self.base / "library/custom")
        self.assertEqual(self.cfg.splits["test"], self.base / "exam")
        os.environ.update(PLATE_ROOT=str(self.base / "shared"), PLATE_TEST_DIR=str(self.base / "env"))
        self.assertEqual(settings().splits["train"], self.base / "shared/custom/fit")
        self.assertEqual(settings().splits["test"], self.base / "env")
        cmd = parse_args(
            [
                "train",
                "--run",
                "trial",
                "--root",
                str(self.base),
                "--data",
                str(self.base / "snapshot"),
                "--val-dir",
                str(self.base / "custom"),
            ]
        )
        self.assertEqual(
            cmd.data,
            dict(
                train=self.base / "snapshot/train", val=self.base / "custom", test=self.base / "snapshot/test"
            ),
        )
        os.environ["PLATE_CONFIG"] = "missing.toml"
        cmd = parse_args(["check", "--config", str(self.config), "--test-dir", str(self.base / "cli")])
        self.assertEqual(cmd.data["test"], self.base / "cli")
        with self.assertRaisesRegex(ValueError, "separate"):
            settings(self.config, overrides={"test": cmd.data["train"] / "test"})
        self.config.write_text('root="."\n[splits]\nvalid="unexpected"\n')
        with self.assertRaisesRegex(ValueError, "Invalid dataset"):
            settings(self.config)
