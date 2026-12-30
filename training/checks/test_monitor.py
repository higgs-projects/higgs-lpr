import fcntl
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from training.monitor import dashboard, runs, snapshot


class MonitorTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.folder = self.root / "experiment"
        self.rec = self.folder / "recognition"
        self.rec.mkdir(parents=True)
        self.log = self.root / "experiment.log"
        self.meta = dict(
            args=dict(action="train", target="recognition", recognizer="svtr", recognition_epochs=2),
            recovery=dict(parent="previous", mode="best", after_epoch=1),
        )
        (self.folder / "run.json").write_text(json.dumps(self.meta))
        self.report = dict(epochs=[dict(epoch=1, exact=98, plates=100)], selected=1)
        (self.rec / "validation.json").write_text(json.dumps(self.report))

    def test_live_progress_and_expiry(self):
        self.log.write_text(
            "private path\nsvtr 1 32 / 64 loss=0.21234 33.1 plates/s\n"
            "svtr 2 32 / 64 loss=0.12345 42.0 plates/s\nsvtr 2 64 / 64 loss="
        )
        (self.rec / "last.pt").write_bytes(b"never deserialize weights")
        (row,) = runs(self.root)
        self.assertEqual(row["phase"], "训练中")
        self.assertEqual(row["current"]["seen"], 32)
        self.assertEqual(row["restart_epoch"], 1)
        self.assertTrue(row["saved"])
        self.assertNotIn("private path", str(row))
        self.assertEqual(snapshot(self.folder, time.time() + 310)["phase"], "等待更新")

    def test_validation_and_full_scores(self):
        self.log.write_text("svtr 1 32 / 64 loss=0.21234 33.1 plates/s\nfinished\n")
        scores = self.folder / "benchmarks"
        scores.mkdir()
        for source in ("ccpd2019", "crpd"):
            report = dict(source=source, limited=source == "crpd", total=dict(plates=12, exact=11))
            (scores / f"{source}.province.json").write_text(json.dumps(report))
        (row,) = runs(self.root)
        self.assertEqual(row["phase"], "已完成")
        self.assertIsNone(row["current"])
        self.assertEqual(row["tests"], [dict(source="ccpd2019", plates=12, exact=11)])

    def test_partial_report_and_error(self):
        (self.rec / "validation.json").write_text('{"epochs":')
        self.log.write_text("Traceback (most recent call last):\n")
        (row,) = runs(self.root)
        self.assertEqual(row["phase"], "运行异常")
        self.assertEqual(row["epochs"], [])
        self.meta["args"]["target"] = "detector"
        (self.folder / "run.json").write_text(json.dumps(self.meta))
        self.assertFalse(runs(self.root))

    def test_internal_denominator_includes_original_crops(self):
        (self.folder / "test.json").write_text(
            json.dumps(dict(counts=dict(rectified=2, recognition_exact=1, crops=9, crop_exact=7)))
        )
        self.assertEqual(
            snapshot(self.folder, time.time())["tests"], [dict(source="internal", plates=11, exact=8)]
        )


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_independent_gpu_workers(self):
        for gpu, arm in enumerate(("slow", "isolated")):
            worker = self.root / "context-06/workers" / arm
            worker.mkdir(parents=True)
            (worker / "status.json").write_text(json.dumps(dict(state="training", gpu=str(gpu))))
            lock = self.enterContext((worker / "queue.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX)
        rows = dashboard(self.root)["queues"]
        self.assertEqual({r["gpu"]: r["current"] for r in rows},
                         {"0": "context-06-slow", "1": "context-06-isolated"})
        self.assertTrue(all(r["state"] == "running" and len(r["jobs"]) == 1 for r in rows))

    def queue(self, name, plan, status=None):
        folder = self.root / name
        folder.mkdir()
        (folder / "plan.json").write_text(json.dumps(plan))
        if status:
            (folder / "status.json").write_text(json.dumps(status))
        lock = self.enterContext((folder / "queue.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX)
        return lock

    def test_waiting_and_baselines_are_not_training(self):
        self.queue("vision", {"study": {"previous": "old"}})
        (self.root / "vision/queue.log").write_text("All image-level experiments finished\nexit=0 Tue\n")
        self.queue(
            "prefix",
            {"study": {"previous": "vision", "arms": {"prefix": {}, "combined": {}}}},
            {"state": "training", "arm": "prefix"},
        )
        plan = {
            "after": "prefix",
            "networks": ["cnn_ctc", "spatial_attention", "svtr"],
            "arms": list("ABCDEF"),
        }
        self.queue("ocr", plan, {"state": "waiting", "after": "prefix"})
        a, b, c = dashboard(self.root)["queues"]
        self.assertEqual([a["state"], b["state"], c["state"]], ["complete", "running", "waiting"])
        self.assertEqual(b["current"], "prefix-prefix")
        self.assertEqual(len(c["jobs"]), 15)
        self.assertEqual(c["after"], b["key"])
        status = self.root / "ocr/status.json"
        for arms, current in [(["A", "mixed-01"], None), (["D"], "ocr-cnn-ctc-d")]:
            status.write_text(
                json.dumps({"state": "evaluating", "network": "cnn_ctc", "arms": arms, "source": "crpd"})
            )
            item = dashboard(self.root)["queues"][-1]
            self.assertEqual(item["current"], current)
            self.assertEqual(item["source"], "crpd")

    def test_lock_keeps_long_evaluation_live_until_interrupted(self):
        lock = self.queue(
            "study",
            {"study": {"arms": ["prefix"]}},
            {"state": "evaluating", "arm": "prefix", "source": "internal"},
        )
        folder = self.root / "study-prefix"
        folder.mkdir()
        meta = dict(
            args=dict(
                action="train", target="recognition", recognizer="spatial_attention", recognition_epochs=15
            )
        )
        (folder / "run.json").write_text(json.dumps(meta))
        os.utime(folder / "run.json", (1, 1))
        self.assertEqual(runs(self.root)[0]["phase"], "评测中")
        lock.close()
        result = dashboard(self.root)
        self.assertEqual(result["queues"][0]["state"], "interrupted")
        self.assertEqual(result["runs"][0]["phase"], "已中断")

    def test_failure_blocks_dependents_without_exposing_error_text(self):
        self.queue("a", {}, {"state": "failed", "reason": "private path"})
        self.queue("b", {}, {"state": "waiting", "after": "a"})
        result = dashboard(self.root)
        self.assertEqual([q["state"] for q in result["queues"]], ["failed", "blocked"])
        self.assertNotIn("private path", str(result))

    def test_log_only_queue_and_no_new_lock_files(self):
        self.queue("vision", {"study": {"previous": "old"}})
        (self.root / "vision/queue.log").write_text("Training vision-full\nEvaluating vision-full\n")
        result = dashboard(self.root)
        self.assertEqual(result["queues"][0]["step"], "evaluating")
        self.assertEqual(result["queues"][0]["current"], "vision-full")
        (self.root / "unrelated").mkdir()
        dashboard(self.root)
        self.assertEqual(list((self.root / "unrelated").iterdir()), [])
