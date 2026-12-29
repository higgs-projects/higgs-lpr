"""Check the guide's commands without starting training or opening the shared dataset."""

import io
import shlex
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from experiments import run
from training.cli import parse_args


class ExperimentGuideTests(unittest.TestCase):
    def test_examples_resolve_on_both_devices(self):
        guide = Path(run.__file__).with_name("README.md").read_text()
        prefix = "uv run --locked -m experiments.run "
        steps = set()
        for line in guide.replace("\\\n", " ").splitlines():
            if not line.startswith(prefix):
                continue
            for device in ("mps", "cuda"):
                argv = shlex.split(line.removeprefix(prefix).replace("$device", device))
                with self.subTest(command=argv), patch.object(sys, "argv", ["run", *argv]):
                    args = run.arguments()
                    steps.add(args.step)
                    if args.step == "compare":
                        continue
                    with patch("subprocess.run") as proc, redirect_stdout(io.StringIO()):
                        sys.argv.append("--dry-run")
                        run.main()
                        proc.assert_not_called()
                    if args.step == "train":
                        (cmd,) = run.commands(args)
                        parsed = parse_args(list(map(str, cmd[1:])))
                        self.assertEqual(parsed.recognition_device, device)
                        self.assertEqual(parsed.recognizer, args.model)
                        self.assertEqual(parsed.target, "recognition")
        self.assertEqual(steps, {"check", "reference", "sample", "train", "evaluate", "benchmark", "compare"})

    def test_partial_results_cannot_be_compared_with_full_results(self):
        report = dict(
            source="crpd",
            index_sha256="abc",
            evaluation={},
            geometry="corners",
            limited=False,
            total=dict(images=1, plates=1, exact=1, exact_per_plate=1.0),
            prefix_macro_accuracy=1.0,
            time_of_day=dict(day=dict(accuracy=None), night=dict(accuracy=None), unknown=dict(plates=1)),
        )
        files = [Path("a/result.json"), Path("b/result.json")]
        with patch.object(Path, "glob", return_value=files), patch.object(Path, "read_text", return_value=""):
            with patch("json.loads", side_effect=[report, dict(report, limited=True)]):
                with self.assertRaisesRegex(SystemExit, "分开查看"):
                    run.compare([Path("reports")])
