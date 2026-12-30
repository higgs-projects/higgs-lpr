"""Publication, build-time selection and the vocabulary shared by both mobile engines."""

import io
import json
import shutil
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from training import ALPHABET, COLORS, MODELS, ROOT, file_sha256
from training.bundle import CATALOG, POSE, REFERENCE, detector_path, recognition_path, stage
from training.cli import parse_args
from training.evaluate import score_plate
from training.inference import RecognitionModel
from training.publish import publish
from training.recognition import INPUTS
from training.recognition.layers.ctc import ORIGINAL, SYMBOLS


class BundleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_mobile_contract(self):
        cpp = (ROOT.parent / "apps/shared/inference/Core.hpp").read_text()
        for alphabet in (ALPHABET, SYMBOLS):
            self.assertIn(alphabet, cpp)
        self.assertIn("".join(COLORS), cpp)
        selected = json.loads((MODELS / "selection.json").read_bytes())["recognizer"]
        self.assertEqual(RecognitionModel(MODELS).recognizer, selected)
        for key in ("spatial_attention", "cnn_ctc", "cnn_ctc_ref"):
            recognition = RecognitionModel(MODELS, recognizer=key)
            self.assertEqual(recognition.recognizer, key)
            self.assertIn(recognition.read(np.zeros((64, 160, 3), np.uint8))[1], COLORS)

    def test_switch_does_not_leave_stale_weights(self):
        for key, reference in [("cnn_ctc", True), ("spatial_attention", False), ("cnn_ctc", False)]:
            selected = stage(self.root, recognizer=key, reference=reference)
            self.assertEqual(selected, key)
            expected = {POSE, "recog.onnx", "interface.json"}
            if reference:
                expected.add(REFERENCE)
                self.assertEqual(
                    file_sha256(self.root / REFERENCE),
                    file_sha256(MODELS / "reference/we0091234" / REFERENCE),
                )
            self.assertEqual({p.name for p in self.root.iterdir()}, expected)
            self.assertEqual(file_sha256(self.root / POSE), file_sha256(detector_path(MODELS)))
            meta = json.loads((self.root / "interface.json").read_bytes())
            self.assertEqual(meta["recognizer"], key)
            self.assertEqual(meta["weights_sha256"], file_sha256(self.root / "recog.onnx"))

    def test_mobile_catalog_and_incremental_build(self):
        library = self.root / "library"
        output = self.root / "app"
        shutil.copytree(MODELS, library)
        stage(output, models=library, reference=True)
        selected = stage(output, models=library, mobile=True, recognizer="cnn_ctc")
        catalog = json.loads((output / CATALOG).read_bytes())
        self.assertEqual(catalog["default"], "cnn_ctc")
        self.assertEqual(selected, catalog["default"])
        entries = {item["recognizer"]: item for item in catalog["recognizers"]}
        self.assertEqual(len(entries), len(catalog["recognizers"]))
        released = {p.name for p in (library / "recognition").iterdir() if p.is_dir()}
        self.assertTrue({"spatial_attention", "cnn_ctc"} <= released)
        self.assertEqual(set(entries), released | {"cnn_ctc_ref", "clearlpr"})
        self.assertEqual(entries["cnn_ctc_ref"]["alphabet"], ORIGINAL)
        self.assertEqual(entries["clearlpr"]["color_order"], [])
        expected = {POSE, CATALOG}
        for key, item in entries.items():
            path = recognition_path(library, key)[1]
            self.assertTrue(item["name"])
            self.assertEqual(item["file"], path.name)
            self.assertEqual(item["weights_sha256"], file_sha256(output / path.name))
            self.assertEqual(
                item["alphabet"], json.loads((path.parent / "interface.json").read_bytes())["alphabet"]
            )
            expected.add(path.name)
        self.assertEqual({p.name for p in output.iterdir()}, expected)

        # Fail the build even when it is a non-default recognizer that has been corrupted.
        folder = library / "recognition/cnn_ctc"
        (folder / "interface.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "differs from"):
            stage(output, models=library, mobile=True, recognizer="spatial_attention")
        self.assertEqual(json.loads((output / CATALOG).read_bytes()), catalog)
        shutil.rmtree(folder)
        stage(output, models=library, mobile=True, recognizer="spatial_attention")
        catalog = json.loads((output / CATALOG).read_bytes())
        self.assertEqual(catalog["default"], "spatial_attention")
        self.assertNotIn("cnn_ctc", [r["recognizer"] for r in catalog["recognizers"]])
        self.assertFalse((output / "recog_cnn_ctc.onnx").exists())

    def test_mac_catalog_and_mobile_isolation(self):
        library = self.root / "library"
        output = self.root / "app"
        shutil.copytree(MODELS, library)
        # Simulate a preview using a copy of a published model, independent of training outputs.
        preview = library / "experimental/cnn_ctc"
        release = library / "recognition/cnn_ctc"
        preview.parent.mkdir(exist_ok=True)
        release.rename(preview)
        selected = stage(output, models=library, macos=True, recognizer="cnn_ctc")
        catalog = json.loads((output / CATALOG).read_bytes())
        self.assertEqual(selected, "cnn_ctc")
        self.assertEqual(catalog["default"], selected)
        entries = {e["recognizer"]: e for e in catalog["recognizers"]}
        self.assertEqual(len(entries), len(catalog["recognizers"]))
        expected = {n for n in INPUTS if any((library / d / n).is_dir() for d in ("recognition", "experimental"))}
        self.assertEqual(set(entries), expected | {"cnn_ctc_ref", "clearlpr"})
        self.assertEqual(entries["clearlpr"]["color_order"], [])
        self.assertEqual(entries["clearlpr"]["alphabet"], ALPHABET)
        self.assertTrue(all("detail" not in entry for entry in entries.values()))
        self.assertEqual(entries["cnn_ctc_ref"]["alphabet"], ORIGINAL)
        for entry in entries.values():
            self.assertEqual(file_sha256(output / entry["file"]), entry["weights_sha256"])

        # A retired entry disappears from both the picker and an incremental app bundle.
        retired = output / "recog_retired.onnx"
        retired.write_bytes(b"old")
        catalog["recognizers"].append({"recognizer": "retired", "file": retired.name})
        (output / CATALOG).write_text(json.dumps(catalog))

        # A formal release supersedes its preview, even if the old snapshot is damaged.
        shutil.copytree(preview, release)
        (preview / "interface.json").write_text("{}")
        stage(output, models=library, macos=True, recognizer="cnn_ctc")
        recognizers = json.loads((output / CATALOG).read_bytes())["recognizers"]
        self.assertFalse(retired.exists())
        self.assertEqual({r["recognizer"] for r in recognizers}, set(entries))
        self.assertEqual([r["name"] for r in recognizers if r["recognizer"] == "cnn_ctc"], ["CNN + CTC"])
        # Without the release, the damaged preview must block the Mac build.
        release.rename(self.root / "held-release")
        with self.assertRaisesRegex(ValueError, "differs from"):
            stage(output, models=library, macos=True)
        (self.root / "held-release").rename(release)
        stage(output, models=library, mobile=True)
        mobile = json.loads((output / CATALOG).read_bytes())["recognizers"]
        self.assertEqual({p.name for p in output.iterdir()}, {POSE, CATALOG, *(r["file"] for r in mobile)})
        self.assertEqual(
            {r["recognizer"] for r in mobile},
            {p.name for p in (library / "recognition").iterdir() if p.is_dir()} | {"cnn_ctc_ref", "clearlpr"},
        )

    def test_clearlpr_is_the_unmodified_number_only_reference(self):
        recognition = RecognitionModel(MODELS, recognizer="clearlpr")
        self.assertEqual(recognition.path.parent, MODELS / "reference/SunlifeV")
        self.assertEqual(
            file_sha256(recognition.path), "e6e5ebd74288cd3af34ae607fa8dc3e813f40fb2684564eb66d83b9af4f1f457"
        )
        self.assertEqual(recognition.size, (160, 64))
        self.assertNotIn("clearlpr", INPUTS)
        image = np.zeros((64, 160, 3), np.uint8)
        number, color, _ = recognition.read(image)
        self.assertIsNone(color)
        counts = Counter()
        score_plate(counts, recognition, image, {"number": number, "color": "蓝"})
        self.assertEqual(counts["recognition_exact"], 1)
        self.assertNotIn("color_labels", counts)

    def test_mobile_can_default_to_either_reference_without_changing_training(self):
        for key in ("clearlpr", "cnn_ctc_ref"):
            self.assertNotIn(key, INPUTS)
            stage(self.root, mobile=True, recognizer=key)
            catalog = json.loads((self.root / CATALOG).read_bytes())
            self.assertEqual(catalog["default"], key)
            self.assertEqual(sum(r["recognizer"] == key for r in catalog["recognizers"]), 1)
        with self.assertRaisesRegex(ValueError, "Unknown recognizer"):
            stage(self.root, mobile=True, recognizer="retired")

    def test_invalid_or_unpublished_selection_never_falls_back(self):
        with self.assertRaisesRegex(ValueError, "Unknown recognizer"):
            stage(self.root, recognizer="../out")
        (self.root / "selection.json").write_text('{"recognizer":"svtr"}')
        with self.assertRaisesRegex(ValueError, "not been published"):
            RecognitionModel(self.root)
        export = recognition_path(MODELS, "cnn_ctc")[1].parent
        with self.assertRaisesRegex(ValueError, "Requested"):
            RecognitionModel(export, recognizer="spatial_attention")

    def test_publish_checks_artifacts_and_preserves_selection(self):
        args = parse_args(["publish", "--run", "tiny", "--target", "recognition", "--confirm", "test"])
        run = self.root / args.run
        library = self.root / "library"
        library.mkdir()
        config = library / "selection.json"
        config.write_text('{"recognizer":"spatial_attention"}')
        export = recognition_path(MODELS, "cnn_ctc")[1].parent
        source = json.loads((export / "source.json").read_bytes())
        (run / "models").mkdir(parents=True)
        for file in source["artifacts"]:
            shutil.copyfile(export / file, run / "models" / file)
        meta = {
            "args": {"action": "train", "run": args.run, "target": args.target, "recognizer": "cnn_ctc"},
            "checkpoints": {"recognition": source["checkpoint_sha256"]},
            "artifacts": source["artifacts"],
        }
        manifest = run / "run.json"
        manifest.write_text(json.dumps(meta))

        # Isolate the existing staging, rollback and legacy-name checks. The full
        # approval path is exercised with a real model in test_acceptance.
        def approved(*args):
            return {"evidence": {"run.json": file_sha256(manifest)}, "review": {"reviewer": "test"}}

        self.enterContext(patch("training.publish.approval", side_effect=approved))
        with redirect_stdout(io.StringIO()):
            publish(run, library=library)
        self.assertEqual(json.loads(config.read_bytes())["recognizer"], "spatial_attention")
        recognition = RecognitionModel(library, recognizer="cnn_ctc")
        self.assertEqual(recognition.recognizer, "cnn_ctc")
        legacy = {
            **meta,
            "args": {**meta["args"], "target": "reader"},
            "checkpoints": {"reader": source["checkpoint_sha256"]},
        }
        manifest.write_text(json.dumps(legacy))
        with redirect_stdout(io.StringIO()):
            publish(run, library=library)
        self.assertEqual(json.loads(manifest.read_bytes()), legacy)
        published = json.loads((library / "recognition/cnn_ctc/source.json").read_bytes())
        self.assertEqual(published["checkpoint_sha256"], source["checkpoint_sha256"])
        manifest.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "Missing"):
            publish(run, target="both", library=library)
        with patch.object(Path, "rename", side_effect=OSError("test")), self.assertRaises(OSError):
            publish(run, library=library)
        meta["artifacts"]["interface.json"] = "bad"
        manifest.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "differs from"):
            publish(run, library=library)
        self.assertEqual(recognition_path(library, "cnn_ctc")[1], recognition.path)
        recognition.path.write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "differs from"):
            recognition_path(library, "cnn_ctc")
