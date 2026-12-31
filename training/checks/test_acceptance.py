"""Offline release checks use synthetic counts, a real ONNX export and a temporary model library."""

import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from training import MODELS, file_sha256
from training.acceptance import SOURCES, accept, assess, reference_for, result
from training.artifacts import read, write_json
from training.bundle import recognition_path
from training.cli import parse_args
from training.evaluation import protocol as evaluation_protocol
from training.formal import resolve, run
from training.publish import publish


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(redirect_stdout(io.StringIO()))
        root = Path(temp)
        self.library = root / "library"
        self.root = root / "data"
        self.folder = root / "candidate"
        self.roles = ["recognition"]
        for path in (
            self.library,
            self.root / "metadata",
            self.root / "benchmarks",
            self.folder / "recognition",
            self.folder / "benchmarks/v2",
            self.folder / "models",
        ):
            path.mkdir(parents=True, exist_ok=True)
        write_json(self.library / "selection.json", dict(recognizer="clearlpr"))
        net, model = recognition_path(MODELS, "cnn_ctc")
        files = read(model.parent / "source.json")["artifacts"]
        for name in files:
            shutil.copyfile(model.parent / name, self.folder / "models" / name)
        self.checkpoint = self.folder / "recognition/recog_cnn_ctc.pt"
        self.checkpoint.write_bytes(b"test fixture")
        split = dict(plates=200, sha256="held-out")
        rect = dict(mode="scene")
        meta = dict(
            args=dict(
                action="train", run="candidate", target="recognition", recognizer=net, recognition_epochs=1
            ),
            data=dict(recognition=dict(test=split)),
            rectification=rect,
            artifacts=files,
            checkpoints=dict(recognition=file_sha256(self.checkpoint)),
        )
        write_json(self.folder / "run.json", meta)
        write_json(self.folder / "recognition/validation.json", dict(selected=1, epochs=[dict(epoch=1)]))
        counts = dict(repeat=12, repeat_exact=12, length_7=180, exact_7=179, length_8=20, exact_8=20)
        write_json(
            self.folder / "test.json",
            dict(
                test=dict(recognition=split),
                rectification=rect,
                recognizer=net,
                artifacts=files,
                counts=dict(rectified=200, recognition_exact=199, **counts),
            ),
        )
        original, weights = reference_for(net)
        write_json(
            self.folder / "benchmarks/v2/reference.json",
            dict(
                evaluation=evaluation_protocol({}),
                recognizer=original,
                sha256=file_sha256(weights),
                mode="scene",
                test=split,
                counts=dict(plates=200, **counts),
            ),
        )
        protocols = {}
        for key in SOURCES:
            directory = self.root / "datasets" / key
            directory.mkdir(parents=True)
            index = directory / "index.jsonl"
            index.write_text(key)
            protocol = dict(
                source=key,
                origin_split="test",
                groups=dict(all=200),
                images=200,
                plates=200,
                index_sha256=file_sha256(index),
            )
            protocols[key] = protocol
            write_json(self.root / f"benchmarks/{key}.json", protocol)
            total = dict(plates=200, images=200, exact=199, evaluated=200)
            row = dict(
                task="annotated_crop_ocr",
                evaluation=evaluation_protocol({}),
                source=key,
                split="test",
                index_sha256=file_sha256(index),
                recognizer=net,
                recognition_sha256=files[model.name],
                geometry="original_crop" if key == "cblprd" else "corners",
                runtime="onnx-cpu",
                limited=False,
                total=total,
                subsets=dict(all=total),
                provinces={"京": dict(plates=200, prefix_correct=200, exact=199)},
            )
            write_json(self.folder / f"benchmarks/v2/{key}.province.json", row)
        write_json(self.root / "metadata/release.json", dict(benchmarks=protocols))

    def paired(self, review):
        review["end_to_end"].update(dataset="paired", independent=True)
        self.evidence("end_to_end", 200, 180, 179)

    def evidence(self, key, n, correct, before=0):
        with (self.folder / f"{key}.jsonl").open("w") as out:
            for i in range(n):
                expected = f"京A{i:05d}"
                print(
                    json.dumps(
                        dict(
                            id=f"{i:064x}",
                            expected=expected,
                            predicted=expected if i < correct else "",
                            baseline=expected if i < before else "",
                        )
                    ),
                    file=out,
                )

    def review(self):
        self.assertEqual(accept(self.folder, self.roles, self.root)["status"], "awaiting_review")
        review = read(self.folder / "review.template.json")
        review["reviewer"] = "fixture"
        review["blind"].update(dataset="separate", independent=True)
        self.evidence("blind", 1000, 995)
        self.paired(review)
        for device in review["devices"].values():
            device.update(p95_ms=12, peak_mb=42, parity_ok=True, thermal_ok=True)
        write_json(self.folder / "review.json", review)
        self.assertEqual(accept(self.folder, self.roles, self.root)["status"], "ready")
        return file_sha256(self.folder / "acceptance.json")

    def test_character_stage_alone_cannot_pass_release(self):
        path = self.folder / "recognition/validation.json"
        write_json(path, dict(read(path), stage="ocr"))
        with self.assertRaisesRegex(ValueError, "OCR-only experiment"):
            accept(self.folder, self.roles, self.root)

    def test_confirmation_and_real_publish_to_temporary_library(self):
        with self.assertRaises(ValueError):
            publish(self.folder, library=self.library)
        digest = self.review()
        with self.assertRaises(ValueError):
            publish(self.folder, library=self.library, confirm="yes")
        self.assertFalse((self.library / "recognition").exists())
        publish(self.folder, library=self.library, confirm=digest)
        self.assertEqual(read(self.library / "selection.json")["recognizer"], "clearlpr")
        _, path = recognition_path(self.library, "cnn_ctc")
        source = read(path.parent / "source.json")
        self.assertEqual(source["acceptance_sha256"], digest)
        self.assertEqual(source["reviewer"], "fixture")

    def test_stale_evidence_or_model_blocks_publish(self):
        digest = self.review()
        for name in (
            "review.json",
            "test.json",
            "recognition/validation.json",
            "benchmarks/v2/crpd.province.json",
            "recognition/recog_cnn_ctc.pt",
            "models/interface.json",
            "run.json",
        ):
            path = self.folder / name
            raw = path.read_bytes()
            with self.subTest(name=name):
                if name == "review.json":
                    write_json(path, dict(read(path), reviewer="different"))
                else:
                    path.write_bytes(raw + b" ")
                with self.assertRaises(ValueError):
                    publish(self.folder, library=self.library, confirm=digest)
                path.write_bytes(raw)
        self.assertFalse((self.library / "recognition").exists())

    def test_detector_approval_cannot_also_release_recognition(self):
        from training.bundle import POSE, detector_path

        meta = read(self.folder / "run.json")
        test = read(self.folder / "test.json")
        meta["args"]["target"] = "both"
        checkpoint = self.folder / "detector/best.pt"
        checkpoint.parent.mkdir()
        checkpoint.write_bytes(b"detector fixture")
        meta["checkpoints"]["detector"] = file_sha256(checkpoint)
        shutil.copyfile(detector_path(MODELS), self.folder / "models" / POSE)
        meta["artifacts"][POSE] = file_sha256(self.folder / "models" / POSE)
        test["artifacts"] = meta["artifacts"]
        test["counts"].update(plates=50, predictions=51, matched=49, cascade_exact=47)
        test["test"]["detector"] = dict(plates=50, sha256="scenes")
        meta["data"]["detector"] = dict(test=test["test"]["detector"])
        write_json(self.folder / "test.json", test)
        write_json(self.folder / "run.json", meta)
        both = assess(self.folder, ["detector", "recognition"], self.root)
        self.assertEqual(both["cascade"], dict(exact=47, plates=50))
        self.roles = ["detector"]
        accept(self.folder, self.roles, self.root)
        review = read(self.folder / "review.template.json")
        review["reviewer"] = "fixture"
        self.paired(review)
        for device in review["devices"].values():
            device.update(p95_ms=12, peak_mb=42, parity_ok=True, thermal_ok=True)
        write_json(self.folder / "review.json", review)
        accept(self.folder, self.roles, self.root)
        digest = file_sha256(self.folder / "acceptance.json")
        with self.assertRaisesRegex(ValueError, "different target"):
            publish(self.folder, library=self.library, confirm=digest)
        publish(self.folder, target="detector", library=self.library, confirm=digest)
        self.assertTrue((self.library / "detector" / POSE).is_file())
        self.assertFalse((self.library / "recognition").exists())

    def test_manual_evidence_must_be_representative_paired_and_pinned(self):
        digest = self.review()
        self.evidence("blind", 1, 1)
        with self.assertRaisesRegex(ValueError, "1000"):
            accept(self.folder, self.roles, self.root)
        self.evidence("blind", 1000, 994)
        with self.assertRaisesRegex(ValueError, "Blind OCR"):
            accept(self.folder, self.roles, self.root)
        self.evidence("blind", 1000, 995)
        for n, exact, base in [(1000, 0, 0), (200, 178, 179), (199, 199, 199)]:
            self.evidence("end_to_end", n, exact, base)
            with self.assertRaises(ValueError):
                accept(self.folder, self.roles, self.root)
        self.evidence("end_to_end", 200, 180, 179)
        self.assertEqual(accept(self.folder, self.roles, self.root)["status"], "ready")
        self.evidence("end_to_end", 200, 181, 179)
        with self.assertRaisesRegex(ValueError, "stale"):
            publish(self.folder, library=self.library, confirm=digest)
        self.evidence("end_to_end", 200, 180, 179)
        with (
            patch("training.acceptance.runtime", return_value={"detector": "changed"}),
            self.assertRaises(ValueError),
        ):
            publish(self.folder, library=self.library, confirm=digest)

    def test_strict_default_and_explicit_reviewed_subset(self):
        path = self.folder / "benchmarks/v2/crpd.province.json"
        row = read(path)
        for counts in (row["total"], row["subsets"]["all"]):
            counts.update(plates=200, exact=198, unresolved=2)
        row["provinces"]["京"]["exact"] = 198
        audit = {("a", 1): {}, ("b", 2): {}}
        row["evaluation"] = evaluation_protocol(audit)
        write_json(path, row)
        with patch(
            "training.acceptance.audit_review", side_effect=lambda key, _: audit if key == "crpd" else {}
        ):
            self.assertEqual(assess(self.folder, self.roles, self.root)["status"], "failed")
            checked = assess(self.folder, self.roles, self.root, score_set="reviewed")
            self.assertEqual(checked["status"], "awaiting_review")
            self.assertEqual(checked["scores"]["crpd"]["official"]["missing"], 1)
            self.assertEqual(checked["scores"]["crpd"]["reviewed"]["plates"], 198)
            row["evaluation"]["layout"] = "raw"
            write_json(path, row)
            with self.assertRaises(ValueError):
                assess(self.folder, self.roles, self.root, score_set="reviewed")

    def test_incomplete_recheck_clears_approval(self):
        digest = self.review()
        (self.folder / "benchmarks/v2/crpd.province.json").unlink()
        with self.assertRaisesRegex(ValueError, "Invalid acceptance evidence"):
            accept(self.folder, self.roles, self.root)
        self.assertEqual(read(self.folder / "acceptance.json")["status"], "failed")
        with self.assertRaises(ValueError):
            publish(self.folder, library=self.library, confirm=digest)

    def test_each_source_gated_by_counts_and_subgroups(self):
        self.assertEqual(result(199, 198)["missing"], 1)
        self.assertEqual(result(200, 199)["missing"], 0)
        self.assertEqual(result(4364, 4342)["missing"], 1)
        path = self.folder / "benchmarks/v2/crpd.province.json"
        row = read(path)
        for c in (row["total"], row["subsets"]["all"]):
            c.update(exact=198, exact_per_plate=1)
        row["provinces"]["京"]["exact"] = 198
        write_json(path, row)
        baseline = self.folder / "benchmarks/v2/reference.json"
        ref = read(baseline)
        ref["counts"]["exact_7"] = 180
        write_json(baseline, ref)
        report = accept(self.folder, self.roles, self.root)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["scores"]["crpd"]["missing"], 1)
        self.assertEqual(len(report["failures"]), 2)
        with self.assertRaises(ValueError):
            publish(self.folder, library=self.library, confirm=file_sha256(self.folder / "acceptance.json"))

    def test_partial_or_mismatched_data_is_rejected(self):
        path = self.folder / "benchmarks/v2/cblprd.province.json"
        row = read(path)
        for change in (
            dict(limited=True),
            dict(split="train"),
            dict(geometry="box"),
            dict(recognition_sha256="old"),
            dict(index_sha256="old"),
            dict(subsets={}),
            dict(provinces={}),
            dict(total=dict(row["total"], plates=201)),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                write_json(path, dict(row, **change))
                assess(self.folder, self.roles, self.root)
        write_json(path, row)
        (self.root / "datasets/crpd/index.jsonl").write_text("changed")
        with self.assertRaises(ValueError):
            assess(self.folder, self.roles, self.root)

    def test_missing_or_failed_manual_checks(self):
        self.review()
        path = self.folder / "review.json"
        review = read(path)
        for change in (
            dict(candidate="other"),
            dict(blind=dict(review["blind"], independent=False)),
            dict(blind=dict(review["blind"], exact=198)),
            dict(devices=dict(review["devices"], ios=dict(review["devices"]["ios"], parity_ok=False))),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                write_json(path, dict(review, **change))
                accept(self.folder, self.roles, self.root)

    def test_formal_plan_is_read_only_and_strict(self):
        output = self.folder.parent
        path = output / "config.toml"
        path.write_text('recognizer="cnn_ctc"\nrecipe="baseline"\ndevice="cpu"\nepochs=2\nbatch=3\n')
        opts = parse_args(["formal", "--run", "planned", "--profile", str(path), "--plan"])
        args, _ = resolve(opts, output)
        self.assertEqual(
            (args.recognizer, args.recognition_epochs, args.recognition_batch, args.recognition_device),
            ("cnn_ctc", 2, 3, "cpu"),
        )
        self.assertEqual(args.formal["sha256"], file_sha256(path))
        opts.device = "cuda"
        cuda, snapshot = resolve(opts, output)
        self.assertEqual(cuda.recognition_device, "cuda")
        self.assertEqual(snapshot, path.read_bytes())
        with patch("training.pipeline.run_pipeline") as train:
            run(opts, output)
            train.assert_not_called()
        self.assertFalse((output / "planned").exists())
        path.write_text(path.read_text() + "publish=true\n")
        with self.assertRaises(ValueError):
            resolve(opts, output)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["publish", "--run", "candidate"])

    def test_candidate_bundle_never_changes_shared_models(self):
        from training.bundle import CATALOG, stage

        for mode in ("mobile", "macos"):
            dest = self.root / mode
            key = stage(dest, candidate=self.folder, **{mode: True})
            self.assertEqual(key, "cnn_ctc")
            item = next(r for r in read(dest / CATALOG)["recognizers"] if r["recognizer"] == key)
            self.assertIn("候选", item["name"])
            self.assertEqual(
                file_sha256(dest / item["file"]), file_sha256(self.folder / "models" / item["file"])
            )
        with self.assertRaises(ValueError):
            stage(self.root / "wrong", candidate=self.folder, recognizer="clearlpr", mobile=True)


class FormalTrainingTests(unittest.TestCase):
    def test_cpu_training_to_rejected_report(self):
        """A small real train/export/evaluation. Public images are fixture pixels."""
        import hashlib
        import json
        import os

        import cv2
        import numpy as np

        from training import COLORS
        from training.__main__ import main
        from training.checks.test_tasks import add_image, fixtures
        from training.data.manifest import record, write_line
        from training.data.paths import settings
        from training.data.tasks import check_tasks

        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        out = root / "output"
        self.enterContext(patch.dict(os.environ, {"PLATE_ROOT": str(root)}, clear=True))
        self.enterContext(patch("training.pipeline.OUTPUT", out))
        self.enterContext(patch("training.__main__.OUTPUT", out))
        self.enterContext(redirect_stdout(io.StringIO()))
        cfg = settings()
        fixtures(cfg)
        # The shared fixture already links one blue crop to each split.
        for i, split in enumerate(("train", "val")):
            for j, color in enumerate(COLORS):
                if color == "蓝":
                    continue
                image = np.full((48, 160, 3), 10 * j + i, np.uint8)
                raw = cv2.imencode(".png", image)[1].tobytes()
                row = record(
                    f"{j}.png", hashlib.sha256(raw).hexdigest(), 160, 48,
                    [dict(number=None, color=color, corners=None)],
                    split=split, kind="color", source="fixture",
                )
                add_image(cfg.tasks["color"] / split, raw, row)
        tasks = {k: cfg.tasks[k] for k in ("detector", "recognition", "color")}
        for task, counts in check_tasks(tasks, published=False).items():
            path = tasks[task] / "metadata"
            path.mkdir()
            write_json(path / "dataset.json", dict(task=task, splits=counts))
        (root / "benchmarks").mkdir()
        (root / "metadata").mkdir()
        protocols = {}
        for key in SOURCES:
            index = root / f"datasets/{key}/index.jsonl"
            index.parent.mkdir(parents=True)
            plate = dict(number="京A12345", corners=[[1, 1], [152, 1], [152, 45], [1, 45]])
            index.write_text(
                json.dumps(
                    dict(
                        source=key,
                        subset="all",
                        origin_split="test",
                        plates=[plate],
                        width=160,
                        height=48,
                        sha256="a" * 64,
                    )
                )
                + "\n"
            )
            protocols[key] = dict(
                source=key,
                origin_split="test",
                groups=dict(all=1),
                images=1,
                plates=1,
                index_sha256=file_sha256(index),
            )
            write_json(root / f"benchmarks/{key}.json", protocols[key])
        # The baseline also reserves the synthetic validation identities.
        val = cfg.tasks["cblprd"] / "val"
        val.mkdir()
        with (val / "labels.jsonl").open("w") as stream:
            write_line(
                stream,
                record(
                    "val.png",
                    "a" * 64,
                    160,
                    48,
                    [dict(number="京A12345", plate_type="普通蓝牌", corners=None, color="蓝")],
                    split="val",
                    kind="crop",
                    source="cblprd",
                ),
            )
        write_json(root / "metadata/release.json", dict(benchmarks=protocols))
        (root / "tiny.toml").write_text(
            '[dataset]\ntask="recognition"\n[sampling]\nstrategy="natural"\nsamples_per_epoch=3\n'
        )
        profile = root / "cpu.toml"
        profile.write_text(
            'recognizer="clearlpr"\nrecipe="tiny.toml"\ndevice="cpu"\nepochs=1\nbatch=3\ncolor_epochs=1\n'
        )
        with (
            patch("training.benchmark.load_image", return_value=np.zeros((48, 160, 3), np.uint8)),
            patch("training.publish.publish") as publish_model,
        ):
            with self.assertRaises(SystemExit) as stopped:
                main(["formal", "--profile", str(profile), "--run", "tiny"])
            self.assertEqual(stopped.exception.code, 1)
            publish_model.assert_not_called()
        folder = out / "tiny"
        self.assertTrue(read(folder / "recognition/color.json")["ocr_unchanged"])
        self.assertEqual((folder / "formal.toml").read_bytes(), profile.read_bytes())
        report = read(folder / "acceptance.json")
        self.assertEqual(report["status"], "failed")
        self.assertEqual(len(report["scores"]), len(SOURCES) + 1)
        self.assertEqual(report["scores"]["internal"]["plates"], 3)
        self.assertEqual(report["reference"], "clearlpr_ref")
        with patch("training.benchmark.benchmark") as replay, self.assertRaises(SystemExit):
            main(["accept", "--run", "tiny", "--measure"])
        replay.assert_not_called()
