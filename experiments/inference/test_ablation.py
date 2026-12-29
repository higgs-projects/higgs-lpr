"""Small deterministic tests for metrics and inference gating. No models or data required."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from apps.shared.inference.generate_rules import FIELDS

from .ablation import ARMS, score
from .report import NAMES, checked_rows, compare


class MetricsTest(unittest.TestCase):
    def test_replay_switches_use_shared_rule_labels(self):
        switches = {key: title for key, _, title, _, _, _, unit, *_ in FIELDS if unit == "bool"}
        for key in (*ARMS, "hdScan", "policeLive"):
            with self.subTest(key=key):
                self.assertIn(key, switches)
                self.assertEqual(NAMES[key], switches[key])

    def test_paired_cost_and_harm_denominator(self):
        def row(before, after, hit):
            def obs(v, ms):
                return {"returned": int(v is not None), "ok": v is True, "ms": ms}

            return {
                "used": ["expand"] if hit else [],
                "scores": {"expand": obs(before, 12), "full": obs(after, 18 if hit else 12)},
            }

        rows = [
            row(True, False, True),
            row(False, True, True),
            row(True, True, False),
            row(None, False, True),
        ]
        stats = compare(rows, "expand")
        self.assertEqual((stats["fixed"], stats["hurt"], stats["correct"]), (1, 1, 2))
        self.assertEqual((stats["net_pp"], stats["new_wrong"]), (0, 1))
        self.assertEqual((stats["delta_ms"], stats["triggered_delta_ms"]), (4.5, 6))

    def test_matching_excludes_distractors_and_wrong_boxes(self):
        target = np.float32([[0, 0], [60, 0], [60, 20], [0, 20]])
        area = cv2.contourArea(target)
        misplaced = ["A", *(target + 80).ravel()]
        matching = ["A", *target.ravel()]
        both = misplaced + matching
        self.assertEqual(score("full", both, 2, target, area, "A", "photo"), (True, False))
        self.assertEqual(score("full", both, 2, target, area, "A", "multi"), (True, True))
        self.assertEqual(score("full", misplaced, 1, target, area, "A", "multi"), (False, False))
        self.assertEqual(score("full", matching, 1, target, area, "B", "multi"), (True, False))
        self.assertEqual(score("full", [], 0, target, area, "A", "photo"), (False, False))

    def test_incomplete_or_reordered_runs_are_rejected(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            signature = hashlib.sha256(b"a\nb").hexdigest()
            (folder / "protocol.json").write_text(json.dumps({"set_sha256": signature}))
            for ids in (["a"], ["b", "a"], ["a", "a"], ["a", "b"]):
                (folder / "scores.jsonl").write_text("\n".join(json.dumps({"sha256": i}) for i in ids))
                if ids == ["a", "b"]:
                    self.assertEqual(len(checked_rows(folder)), 2)
                else:
                    with self.assertRaises(ValueError):
                        checked_rows(folder)
