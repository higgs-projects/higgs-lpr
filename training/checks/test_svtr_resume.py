"""Interrupt after one batch of the second epoch and compare against an uninterrupted run."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

from training.__main__ import main
from training.checks.test_tasks import fixtures
from training.cli import parse_args
from training.data.paths import settings
from training.recognition import checkpoint
from training.recognition.svtr.net import SVTR


class ResumeTests(unittest.TestCase):
    def test_cli_guards(self):
        args = ["train", "--run", "new", "--recipe", "balanced", "--recognizer", "svtr"]
        for opts in (
            ["--svtr-constant-lr"],
            ["--svtr-constant-lr", "--resume-from", "old", "--svtr-guidance"],
            ["--resume-best"],
            ["--resume-from", "../old"],
            ["--resume-from", "new"],
            ["--resume-from", "old", "--recognizer", "cnn_ctc"],
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args([*args, *opts])

    def exercise(self, device, constant=False):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(tmp).resolve()
        out = root / "output"
        self.enterContext(patch.dict(os.environ, {"PLATE_ROOT": str(root)}, clear=True))
        self.enterContext(patch("training.pipeline.OUTPUT", out))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(checkpoint, "INTERVAL", 1))
        cfg = settings()
        fixtures(cfg)
        recipe = root / "recipe.toml"
        recipe.write_text(
            '[dataset]\ntask="recognition"\nseed=23\n[sampling]\n'
            'strategy="natural"\nsamples_per_epoch=6\n'
            "[deformation]\nsegments=8\nhorizontal=0.2\nvertical=0.045\n"
            "[jitter]\nprobability=0.5\nshift_pixels=2\ncorner_pixels=1\n"
        )

        weights = root / "transfer.pt"
        if constant:
            SVTR().save(weights)

        def launch(run, *extra):
            options = ["--svtr-constant-lr"] if constant else ["--svtr-guidance"]
            if constant and "--resume-from" not in extra:
                options.extend(["--recognition-weights", str(weights)])
            main(
                [
                    "train",
                    "--recognizer",
                    "svtr",
                    *options,
                    "--device",
                    device,
                    "--recognition-epochs",
                    "2",
                    "--recognition-batch",
                    "3",
                    "--data",
                    str(cfg.tasks["recognition"]),
                    "--recipe",
                    str(recipe),
                    "--run",
                    run,
                    *extra,
                ]
            )

        def load(run):
            return torch.load(out / run / "recognition/last.pt", map_location="cpu", weights_only=True)

        save = checkpoint.save

        def interrupt(
            folder, model, guidance, optimizer, scheduler, report, seen, loss, seconds, augmentation=None
        ):
            save(folder, model, guidance, optimizer, scheduler, report, seen, loss, seconds, augmentation)
            if len(report["epochs"]) == 1 and seen == 3:
                raise InterruptedError

        with patch.object(checkpoint, "save", interrupt), self.assertRaises(InterruptedError):
            launch("source")
        src = load("source")
        self.assertEqual(src["seen"], 3)
        self.assertEqual(src["scheduler"]["last_epoch"], 1)
        self.assertTrue(src["optimizer"]["state"])
        self.assertEqual(bool(src["guidance"]), not constant)
        launch("restored", "--resume-from", "source")
        end = load("restored")
        self.assertEqual(end["scheduler"]["last_epoch"], 2)
        self.assertEqual(end["report"]["epochs"][1]["trained"], 6)
        self.assertEqual(end["seen"], 0)
        if constant:
            for state in (src, end):
                self.assertEqual(state["optimizer"]["param_groups"][0]["lr"], 0.0005)
                self.assertEqual(state["report"]["warmup_steps"], 0)
            with self.assertRaisesRegex(ValueError, "learning rate schedule"):
                checkpoint.verify_parent(out / "source", {"args": {}}, False)
        self.assertTrue((out / "restored/models/recog_svtr.onnx").is_file())
        if device == "cpu":
            launch("control")
            full = load("control")
            for field in ("model", "guidance", "optimizer", "scheduler", "cpu_rng"):
                torch.testing.assert_close(end[field], full[field], rtol=0, atol=0)
        launch("warm", "--resume-from", "source", "--resume-best")
        warm = load("warm")
        self.assertEqual(warm["report"]["restart"]["after_epoch"], 1)
        self.assertEqual(warm["report"]["epochs"][0], src["report"]["epochs"][0])
        self.assertEqual(load("source")["seen"], 3)
        self.assertEqual(json.loads((out / "warm/run.json").read_bytes())["recovery"]["mode"], "best")
        with self.assertRaisesRegex(ValueError, "recognition_batch"):
            launch("mismatch", "--resume-from", "source", "--recognition-batch", "2")

    def test_resume_cpu(self):
        self.exercise("cpu")

    def test_constant_lr_resume(self):
        self.exercise("cpu", constant=True)

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_resume_mps(self):
        self.exercise("mps")
