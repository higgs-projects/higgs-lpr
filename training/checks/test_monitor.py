import fcntl
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from training.evaluation.progress import EvaluationProgress
from training.monitor import dashboard, runs, snapshot
from training.monitor.network import architecture, network
from training.monitor.reports import diagnostics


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

    def test_diagnostics_bound_to_export_and_not_in_poll(self):
        self.meta["args"]["recognizer"] = "spatial_attention"
        self.meta["artifacts"] = {"recog_spatial_attention.onnx": "abc"}
        (self.folder / "run.json").write_text(json.dumps(self.meta))
        path = self.folder / "diagnostics.json"
        report = dict(schema=2, model="abc", samples=[{"crop": "preview"}])
        path.write_text(json.dumps(report))
        self.assertEqual(diagnostics("experiment", self.root), report)
        self.assertIsNone(diagnostics("../experiment", self.root))
        self.assertNotIn("preview", str(runs(self.root)))
        path.write_text(json.dumps(dict(report, model="other")))
        self.assertIsNone(diagnostics("experiment", self.root))

    def test_evaluation_progress_is_not_a_completed_score(self):
        self.meta["args"]["formal"] = {"profile": "sample"}
        self.meta["data"] = {"test": {"plates": 10}}
        (self.folder / "run.json").write_text(json.dumps(self.meta))
        (self.folder / "models").mkdir()
        status = runs(self.root)[0]["evaluation"]
        self.assertEqual(status["stage"], "internal")
        self.assertNotIn("seen", status)
        progress = EvaluationProgress(self.folder, "internal")
        progress(1, 0, 10)
        progress(2, 1, 10)
        self.assertEqual(runs(self.root)[0]["evaluation"]["seen"], 1)
        progress(10, 9, 10)
        row = runs(self.root)[0]
        self.assertEqual(row["evaluation"]["exact"], 9)
        self.assertEqual(row["tests"], [])
        (self.folder / "test.json").write_text('{"counts":{"crops":10,"crop_exact":9}}')
        status = runs(self.root)[0]["evaluation"]
        self.assertEqual(status["stage"], "crpd")
        self.assertNotIn("seen", status)
        base = self.folder / "benchmarks/v2"
        base.mkdir(parents=True)
        for key in status["order"][1:]:
            item = dict(source=key, limited=False, total=dict(plates=5, exact=4))
            (base / f"{key}.province.json").write_text(json.dumps(item))
        self.assertEqual(runs(self.root)[0]["evaluation"]["stage"], "reference")
        (base / "reference.json").write_text('{"counts":{"plates":10,"repeat_exact":2,"no_repeat_exact":6}}')
        row = runs(self.root)[0]
        self.assertEqual(row["evaluation"]["reference"]["exact"], 8)
        self.assertEqual(row["phase"], "评测中")
        (self.folder / "acceptance.json").write_text('{"status":"awaiting_review"}')
        self.assertEqual(runs(self.root)[0]["phase"], "已完成")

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

    def test_spatial_features_from_old_log_and_epoch_transition(self):
        self.meta.update(sampling={"real": 100, "synthetic": 20},
                         data={"recognition": {"train": {"plates": 80}, "val": {"plates": 90}}})
        self.meta["args"]["recognizer"] = "spatial_attention"
        (self.folder / "run.json").write_text(json.dumps(self.meta))
        (self.rec / "validation.json").unlink()
        header = "2026-12-30T16:14:03+08:00 experiment GPU 1 GPU-fefe-12\n"
        text = header + "spatial_attention train features 64 cuda:0\n"
        self.log.write_text(text)
        row = runs(self.root)[0]
        self.assertEqual((row["gpu"], row["phase"]), (1, "提取训练特征"))
        self.assertEqual(row["features"]["train"]["budget"], 120)
        self.log.write_text(text + "spatial_attention val features 64 cuda:0\n")
        row = runs(self.root)[0]
        self.assertEqual(row["phase"], "提取验证特征")
        self.assertEqual(row["features"]["train"]["seen"], 120)
        self.assertEqual(row["features"]["val"]["budget"], 90)
        (self.rec / "validation.json").write_text(json.dumps(self.report))
        row = runs(self.root)[0]
        self.assertTrue(row["features"]["val"]["done"])
        self.assertIsNone(row["current"])
        self.assertEqual(row["phase"], "训练中")

    def test_spatial_snapshot_without_redirected_log(self):
        self.meta["args"]["recognizer"] = "spatial_attention"
        (self.folder / "run.json").write_text(json.dumps(self.meta))
        path = self.rec / "progress.json"
        batch = dict(epoch=2, seen=30, budget=70, speed=15.0, loss=0.25, unrelated="private")
        live = dict(features={"val": dict(seen=100, seconds=4, done=True)}, batches=[batch])
        path.write_text(json.dumps(live))
        row = runs(self.root)[0]
        self.assertEqual(row["features"]["val"]["speed"], 25)
        self.assertEqual(row["current"]["seen"], 30)
        self.assertNotIn("private", str(row))
        batch["seen"] = 70
        path.write_text(json.dumps(live))
        self.assertEqual(runs(self.root)[0]["phase"], "验证中")
        self.report["epochs"].append(dict(epoch=2, exact=99, plates=100))
        (self.rec / "validation.json").write_text(json.dumps(self.report))
        self.assertIsNone(runs(self.root)[0]["current"])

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

    def test_graph_and_bounded_metrics(self):
        self.assertIsNone(network("../experiment", self.root))
        self.assertIsNone(network("missing", self.root))
        self.meta["args"]["recipe"] = dict(path="/private/mixed.toml", sampling={"samples_per_epoch": 64})
        (self.folder / "run.json").write_text(json.dumps(self.meta))
        scores = self.folder / "benchmarks/v2"
        scores.mkdir(parents=True)
        item = dict(source="crpd", limited=False, total=dict(plates=3, exact=2),
                    subsets={"single": dict(plates=3, exact=2, ignored="private")})
        (scores / "crpd.province.json").write_text(json.dumps(item))
        row = runs(self.root)[0]
        self.assertEqual((row["recipe"], row["budget"]), ("mixed", 64))
        self.assertEqual(row["tests"][0]["subsets"], {"single": dict(plates=3, exact=2)})
        self.assertNotIn("private", str(row))

    def test_recognition_graphs(self):
        for model, steps in [("spatial_attention", 8), ("svtr", 42), ("cnn_ctc", 21), ("translprnet", 8)]:
            with self.subTest(model=model):
                graph = architecture(model, {})
                self.assertEqual(graph["nodes"][-2]["output"][1], steps)
                self.assertEqual(graph["nodes"][-1]["output"], [1, 5])
                self.assertEqual(graph["params"], sum(n["params"] for n in graph["nodes"]))

    def test_partial_report_and_error(self):
        (self.rec / "validation.json").write_text('{"epochs":')
        self.log.write_text("Traceback (most recent call last):\n")
        (row,) = runs(self.root)
        self.assertEqual(row["phase"], "运行异常")
        self.assertEqual(row["epochs"], [])
        self.meta["args"]["target"] = "detector"
        (self.folder / "run.json").write_text(json.dumps(self.meta))
        self.assertFalse(runs(self.root))

    def test_internal_subset_scores_are_not_mixed_with_detection(self):
        counts = dict(rectified=4, recognition_exact=3, detected=2)
        data = dict(counts=counts, subsets={"ccpd2019/blur": dict(counts=counts)})
        (self.folder / "test.json").write_text(json.dumps(data))
        row = snapshot(self.folder, time.time())["tests"][0]
        self.assertEqual(row["subsets"], {"ccpd2019/blur": dict(plates=4, exact=3)})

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
