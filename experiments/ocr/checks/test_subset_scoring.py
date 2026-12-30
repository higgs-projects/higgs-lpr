import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from experiments.ocr.scoring import protocol, score
from training import file_sha256
from training.artifacts import write_json
from training.benchmark import benchmark
from training.recognition import INPUTS


class SubsetScoringTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name)
        for folder in (root / "benchmarks",root / "metadata"):
            folder.mkdir()
        key, split = "crpd", "test"
        index = root / "datasets" / key / "index.jsonl"
        index.parent.mkdir(parents=True)
        row = dict(
            source=key,
            origin_split=split,
            subset="multi",
            sha256="image",
            height=32,
            width=100,
            plates=[
                dict(number=None),
                dict(number="京A12345", corners=[[1, 1], [90, 1], [90, 29], [1, 29]]),
            ],
        )
        index.write_text(json.dumps(dict(row, origin_split="train")) + "\n" + json.dumps(row) + "\n")
        spec = dict(
            origin_split=split, plates=2, index_sha256=file_sha256(index), groups={"multi": 1}
        )
        write_json(root / "benchmarks" / f"{key}.json", spec)
        write_json(root / "metadata/release.json", dict(benchmarks={key: spec}))
        index.rename(index.with_name("official.jsonl"))
        index.write_text("{}")
        index.with_name("time_of_day.jsonl").write_text(json.dumps(dict(sha256="image",time_of_day="night")))

    def test_same_denominators_and_plate_positions_for_both_evaluators(self):
        net = "spatial_attention"
        model = Mock(recognizer=net, size=INPUTS[net].size, alphabet="#京A12345", path=Path(__file__))
        model.read.return_value = "京A12345", None, 1
        args = SimpleNamespace(library_root=self.root)
        image = np.zeros((32, 100, 3), np.uint8)
        with (
            patch("training.benchmark.RecognitionModel", return_value=model),
            patch("training.benchmark.load_image", return_value=image),
            patch("experiments.ocr.scoring.load_image", return_value=image),
        ):
            single = benchmark(self.root, "crpd")
            paired = score(args, net, "crpd", protocol(args, "crpd", None), {"one": model})["one"]
        for result in (single, paired):
            self.assertEqual(result["subsets"]["multi"]["plates"], 2)
            self.assertEqual(result["time_of_day"]["night"]["plates"], 2)
            self.assertEqual(result["time_of_day"]["night"]["exact"], 1)
        self.assertEqual(model.read.call_count, 2)
