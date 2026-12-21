"""Publication, build-time selection and the vocabulary shared by both mobile engines."""

import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from training import ALPHABET, COLORS, MODELS, ROOT, file_sha256
from training.bundle import POSE, REFERENCE, detector_path, reader_path, stage
from training.cli import parse_args
from training.inference import Reader
from training.publish import publish
from training.recognition.layers.ctc import SYMBOLS


class BundleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_mobile_contract(self):
        java = (ROOT.parent / "android/app/src/main/java/dev/higgs/lpr/engine/PlateEngine.java").read_text()
        cpp = (ROOT.parent / "ios/HiggsLPR/Core.hpp").read_text()
        for alphabet in (ALPHABET, SYMBOLS):
            self.assertIn(alphabet, java)
            self.assertIn(alphabet, cpp)
        self.assertIn("".join(COLORS), cpp)
        selected = json.loads((MODELS / "selection.json").read_bytes())["recognizer"]
        self.assertEqual(Reader(MODELS).recognizer, selected)
        for key in ("spatial_attention", "cnn_ctc"):
            reader = Reader(MODELS, recognizer=key)
            self.assertEqual(reader.recognizer, key)
            self.assertIn(reader.read(np.zeros((64, 160, 3), np.uint8))[1], COLORS)

    def test_switch_does_not_leave_stale_weights(self):
        for key, reference in [("cnn_ctc", True), ("spatial_attention", False), ("cnn_ctc", False)]:
            selected = stage(self.root, recognizer=key, reference=reference)
            self.assertEqual(selected, key)
            expected = {POSE, "recog.onnx", "interface.json"}
            if reference:
                expected.add(REFERENCE)
            self.assertEqual({p.name for p in self.root.iterdir()}, expected)
            self.assertEqual(file_sha256(self.root / POSE), file_sha256(detector_path(MODELS)))
            meta = json.loads((self.root / "interface.json").read_bytes())
            self.assertEqual(meta["recognizer"], key)
            self.assertEqual(meta["weights_sha256"], file_sha256(self.root / "recog.onnx"))

    def test_invalid_or_unpublished_selection_never_falls_back(self):
        with self.assertRaisesRegex(ValueError, "Unknown recognizer"):
            stage(self.root, recognizer="../out")
        (self.root / "selection.json").write_text('{"recognizer":"svtr"}')
        with self.assertRaisesRegex(ValueError, "not been published"):
            Reader(self.root)
        export = reader_path(MODELS, "cnn_ctc")[1].parent
        with self.assertRaisesRegex(ValueError, "Requested"):
            Reader(export, recognizer="spatial_attention")

    def test_publish_checks_artifacts_and_preserves_selection(self):
        args = parse_args(["publish", "--run", "tiny", "--target", "recognition"])
        run = self.root / args.run
        library = self.root / "library"
        library.mkdir()
        config = library / "selection.json"
        config.write_text('{"recognizer":"spatial_attention"}')
        export = reader_path(MODELS, "cnn_ctc")[1].parent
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
        with redirect_stdout(io.StringIO()):
            publish(run, library=library)
        self.assertEqual(json.loads(config.read_bytes())["recognizer"], "spatial_attention")
        reader = Reader(library, recognizer="cnn_ctc")
        self.assertEqual(reader.recognizer, "cnn_ctc")
        with self.assertRaisesRegex(ValueError, "Missing"):
            publish(run, target="both", library=library)
        with patch.object(Path, "rename", side_effect=OSError("test")), self.assertRaises(OSError):
            publish(run, library=library)
        meta["artifacts"]["interface.json"] = "bad"
        manifest.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "differs from"):
            publish(run, library=library)
        self.assertEqual(reader_path(library, "cnn_ctc")[1], reader.path)
        reader.path.write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "differs from"):
            reader_path(library, "cnn_ctc")
