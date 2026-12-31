"""Exercise the training entry point without starting a training process."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from training import ROOT, file_sha256
from training.__main__ import main
from training.cli import parse_args


class CommandTests(unittest.TestCase):
    @patch.dict(os.environ, clear=True)
    def test_model_options_are_independent(self):
        args = parse_args(
            [
                "train",
                "--run",
                "parallel",
                "--parallel",
                "--detector-size",
                "320",
                "--detector-batch",
                "2",
                "--recognition-batch",
                "16",
                "--recognition-width",
                "512",
            ]
        )
        self.assertEqual((args.detector_size, args.detector_batch), (320, 2))
        self.assertEqual((args.recognition_batch, args.recognition_width), (16, 512))
        self.assertEqual(set(args.tasks), {"detector", "recognition"})

    @patch.dict(os.environ, clear=True)
    def test_recognition_options_resolve_to_one_task(self):
        args = parse_args(
            [
                "train",
                "--run",
                "clearlpr",
                "--target",
                "recognition",
                "--recognition-epochs",
                "2",
                "--recognition-batch",
                "8",
                "--recognition-width",
                "512",
                "--recognition-prefix-cap",
                "120",
            ]
        )
        self.assertEqual(args.target, "recognition")
        self.assertEqual(set(args.tasks), {"recognition"})
        self.assertEqual((args.recognition_epochs, args.recognition_batch), (2, 8))
        self.assertEqual((args.recognition_width, args.recognition_prefix_cap), (512, 120))

    def test_invalid_options_do_not_create_a_run(self):
        for options in (
            ["--detector-size", "100"],
            ["--recognition-batch", "0"],
            ["--target", "recognition", "--parallel"],
            ["--recognizer", "cnn_ctc", "--svtr-guidance"],
            ["--recognizer", "clearlpr", "--clearlpr-aux-ctc"],
            ["--recognizer", "cnn_ctc", "--svtr-upstream"],
            ["--recognizer", "svtr", "--svtr-upstream"],
            ["--recognizer", "svtr", "--target", "recognition", "--color-only", "--svtr-guidance"],
            ["--run", "../outside"],
        ):
            with self.subTest(options=options), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(["train", "--run", "invalid", *options])

    def test_export_records_environment_and_preserves_existing_run(self):
        def export_recognition(target, args, run):
            (run / "staging/recog_clearlpr.onnx").write_bytes(b"fixture")
            return "checkpoint"

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("training.pipeline.OUTPUT", Path(tmp)),
            patch("training.pipeline.run_target", side_effect=export_recognition) as worker,
            redirect_stdout(io.StringIO()),
        ):
            command = ["export", "--run", "example", "--target", "recognition"]
            main(command)
            run = Path(tmp) / "example"
            metadata = json.loads((run / "run.json").read_bytes())
            self.assertEqual(metadata["uv_lock_sha256"], file_sha256(ROOT.parent / "uv.lock"))
            self.assertIsNone(metadata["data"])
            self.assertEqual(metadata["checkpoints"], {"recognition": "checkpoint"})
            self.assertEqual(
                metadata["artifacts"]["recog_clearlpr.onnx"],
                file_sha256(run / "models/recog_clearlpr.onnx"),
            )
            self.assertFalse((run / "staging").exists())
            with self.assertRaises(FileExistsError):
                main(command)
            worker.assert_called_once()

    def test_failure_does_not_publish_partial_models(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("training.pipeline.OUTPUT", Path(tmp)),
            patch("training.pipeline.run_target", side_effect=["detector", RuntimeError("recognition")]),
        ):
            with self.assertRaisesRegex(RuntimeError, "recognition"):
                main(["export", "--run", "incomplete"])
            run = Path(tmp) / "incomplete"
            self.assertTrue((run / "run.json").is_file())
            self.assertFalse((run / "models").exists())
