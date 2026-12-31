import fcntl
import json
import tempfile
import time
import unittest
from pathlib import Path

from training.evaluation.progress import EvaluationProgress
from training.monitor import runs, snapshot
from training.monitor.network import architecture, network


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

    def test_nested_profiles_and_existing_queue(self):
        from training.monitor import run_folder

        group = self.root / "queue"
        group.mkdir()
        nested = group / "cnn_ctc-A"
        nested.mkdir()
        legacy = dict(study=dict(epochs=15, batch=128, models=["cnn_ctc"], seed=3912),
                      recognizer="cnn_ctc", arm="A", sampling={"samples_per_epoch": 262144})
        (nested / "run.json").write_text(json.dumps(legacy))
        (group / "cnn_ctc-A.log").write_text("cnn_ctc A 7 256000 / 262144 loss=0.00485 303.7 plates/s\n")
        active = next(row for row in runs(self.root) if row["run"] == "queue~cnn_ctc-A")
        self.assertEqual((active["goal"], active["batch"], active["phase"]), (15, 128, "训练中"))
        self.assertEqual(active["current"]["seen"], 256000)
        self.assertEqual(active["current"]["epoch"], 7)
        self.assertEqual(run_folder(self.root, active["run"]), nested)
        self.assertIsNone(run_folder(self.root, "../queue~cnn_ctc-A"))
        (self.root / "link").symlink_to(group, target_is_directory=True)
        self.assertIsNone(run_folder(self.root, "link~cnn_ctc-A"))
        (nested / "run.json").write_text(json.dumps(self.meta))
        (nested / "trained").touch()
        (nested / "scores").mkdir()
        (nested / "scores/crpd.json").write_text(json.dumps(dict(metrics=[["汇总", "全部", 3, 0, 0, 0, 66.66667]])))
        self.assertEqual(snapshot(nested, time.time())["phase"], "评测中")
        (nested / "evaluated").touch()
        result = snapshot(nested, time.time())
        self.assertEqual(result["phase"], "已完成")
        self.assertEqual(result["tests"], [dict(source="crpd", plates=3, exact=2)])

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

    def test_independent_scene_reports(self):
        digest = "a" * 64
        self.meta.update(checkpoints={"recognition": digest}, artifacts={"recog_svtr.onnx": "b" * 64})
        (self.folder / "run.json").write_text(json.dumps(self.meta))
        self.report["epochs"].append(dict(epoch=2, exact=90, plates=100))
        (self.rec / "validation.json").write_text(json.dumps(self.report))
        folder = self.root / "scene-ocr-22"
        folder.mkdir()
        for key in ("ccpd2019", "ccpd2020", "crpd", "cblprd", "weather", "custom", "base"):
            item = dict(
                source="ccpd2019" if key in ("weather", "base") else key,
                partition=key, recognizer="svtr_plate", selected_epoch=1, checkpoint_sha256=digest,
                evaluation=dict(version="ocr/v2", layout="annotated"),
                total=dict(plates=100, exact=90, evaluated=97),
            )
            if key == "ccpd2019":
                item["subsets"] = dict(blur=dict(plates=40, exact=32), tilt=dict(plates=60, exact=58))
            path = folder / f"{key}.svtr_plate.json"
            path.write_text(json.dumps(item))
        future = time.time() + 3600
        self.assertEqual(snapshot(self.folder, future)["phase"], "等待更新")
        (folder / "plate.done").touch()
        row = snapshot(self.folder, future)
        self.assertEqual(row["phase"], "已完成")
        self.assertTrue(row["independent"])
        self.assertIsNone(row["evaluation"])
        by_source = {r["source"]: r for r in row["tests"]}
        self.assertEqual(len(by_source), 7)
        self.assertEqual(by_source["ccpd2019"]["subsets"]["blur"], dict(plates=40, exact=32))
        self.assertEqual(by_source["weather"]["plates"], 100)
        self.assertEqual({k for k, r in by_source.items() if r["diagnostic"]}, {"base", "custom"})
        self.assertNotIn(digest, str(row))
        for invalid in (dict(checkpoint_sha256="c" * 64), dict(selected_epoch=2), dict(total={}), dict(limited=True)):
            path.write_text(json.dumps({**item, **invalid}))
            row = snapshot(self.folder, future)
            self.assertEqual((row["tests"], row["phase"]), ([], "等待更新"))
        path.write_text(json.dumps(item))
        self.meta["args"]["formal"] = {"profile": "sample"}
        (self.folder / "run.json").write_text(json.dumps(self.meta))
        row = snapshot(self.folder, future)
        self.assertFalse(row["independent"])
        self.assertEqual(row["evaluation"]["stage"], "internal")

    def test_spatial_features_from_old_log_and_epoch_transition(self):
        self.meta.update(sampling={"real": 100, "synthetic": 20},
                         data={"recognition": {"train": {"plates": 80}, "val": {"plates": 90}}})
        self.meta["args"]["recognizer"] = "clearlpr"
        (self.folder / "run.json").write_text(json.dumps(self.meta))
        (self.rec / "validation.json").unlink()
        header = "2026-12-30T16:14:03+08:00 experiment GPU 1 GPU-fefe-12\n"
        text = header + "clearlpr train features 64 cuda:0\n"
        self.log.write_text(text)
        row = runs(self.root)[0]
        self.assertEqual((row["gpu"], row["phase"]), (1, "提取训练特征"))
        self.assertEqual(row["features"]["train"]["budget"], 120)
        self.log.write_text(text + "clearlpr val features 64 cuda:0\n")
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
        self.meta["args"]["recognizer"] = "clearlpr"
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
        self.meta["args"]["recipe"] = dict(path="/private/balanced.toml", sampling={"samples_per_epoch": 64})
        (self.folder / "run.json").write_text(json.dumps(self.meta))
        scores = self.folder / "benchmarks/v2"
        scores.mkdir(parents=True)
        item = dict(source="crpd", limited=False, total=dict(plates=3, exact=2),
                    subsets={"single": dict(plates=3, exact=2, ignored="private")})
        (scores / "crpd.province.json").write_text(json.dumps(item))
        row = runs(self.root)[0]
        self.assertEqual((row["recipe"], row["budget"]), ("balanced", 64))
        self.assertEqual(row["tests"][0]["subsets"], {"single": dict(plates=3, exact=2)})
        self.assertNotIn("private", str(row))

    def test_recognition_graphs(self):
        for model, steps in [("clearlpr", 8), ("svtr", 42), ("cnn_ctc", 21)]:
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

    def test_run_lock_keeps_slow_run_live(self):
        locks = self.root / ".locks"
        locks.mkdir()
        future = time.time() + 3600
        lock = self.enterContext((locks / "run-experiment.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX)
        self.assertEqual(snapshot(self.folder, future)["phase"], "训练中")
        lock.close()
        self.assertEqual(snapshot(self.folder, future)["phase"], "等待更新")
