import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from training.monitor import diagnostic
from training.monitor.diagnostic import __main__ as worker
from training.monitor.diagnostic.explain import emitted
from training.monitor.diagnostic.projection import align, project
from training.recognition import ONNX_FILES


class DiagnosticTests(unittest.TestCase):
    def test_ctc_steps_and_alignment(self):
        ids = np.array([4, 4, 0, 4, 1, 0])
        self.assertEqual(emitted(ids, True).tolist(), [0, 3, 4])
        self.assertEqual(emitted(ids, False).tolist(), [0, 1, 3, 4])
        self.assertEqual(align("皖A7", "川7"), [[1, 0], [2, None], [3, 1]])
        self.assertEqual(align("皖A", "皖XA"), [[1, 0], [0, 1], [2, 2]])
        self.assertEqual(align("皖", ""), [[1, None]])

    def test_projection_preserves_omissions(self):
        rows = [
            dict(truth="皖A", predicted="川", features=np.array([[i, 1, i**2]]), tokens=[{}])
            for i in range(6)
        ]
        project(rows)
        for row in rows:
            self.assertNotIn("features", row)
            self.assertEqual(row["pairs"][1], [2, None])
            for method in ("pca", "umap"):
                self.assertTrue(np.isfinite(row["tokens"][0][method]).all())

    def test_only_matching_artifacts_are_served(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(diagnostic, "CACHE", Path(tmp)):
            root = Path(tmp)
            model = "svtr"
            name = ONNX_FILES[model]
            digest = "a" * 64
            run = root / "example"
            (run / "models").mkdir(parents=True)
            (run / "models" / name).touch()
            meta = dict(args=dict(recognizer=model), artifacts={name: digest})
            (run / "run.json").write_text(json.dumps(meta))
            row = dict(model=model, run=run.name, phase="已完成")
            self.assertEqual(diagnostic.state(row, root)["state"], "queued")
            folder = root / digest
            folder.mkdir()
            info = dict(schema=diagnostic.SCHEMA, digest=digest, model=model, state="ready")
            (folder / "status.json").write_text(json.dumps(info))
            (folder / "report.json").write_text(json.dumps(dict(info, samples=["private"])))
            state = diagnostic.state(row, root)
            self.assertEqual(state["state"], "ready")
            self.assertNotIn("private", str(state))
            self.assertEqual(diagnostic.report(run.name, root)["samples"], ["private"])
            self.assertIsNone(diagnostic.report("../example", root))
            meta["artifacts"][name] = "b" * 64
            (run / "run.json").write_text(json.dumps(meta))
            self.assertIsNone(diagnostic.report(run.name, root))

    def test_worker_skips_training_and_unfinished_evaluation(self):
        rows = [
            dict(model="svtr", run=name, phase=phase, evaluation=dict(stage=stage), tests=[{}])
            for name, phase, stage in (
                ("live", "训练中", "internal"),
                ("eval", "已完成", "reference"),
                ("final", "已完成", "done"),
            )
        ]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(worker, "OUTPUT", Path(tmp)),
            patch.object(worker, "dashboard", return_value={"runs": rows}),
            patch.object(worker, "published", return_value=[]),
            patch.object(worker, "state", return_value={"state": "queued"}),
        ):
            job = Path(tmp) / ".jobs/final"
            job.mkdir(parents=True)
            (job / "launch").touch()
            self.assertEqual(list(worker.candidates()), [])
            (job / "complete").touch()
            self.assertEqual(list(worker.candidates()), [rows[-1]])
