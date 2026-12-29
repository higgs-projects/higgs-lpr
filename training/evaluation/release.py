"""Evidence linking a reviewed release to the deployed models, rules and paired results."""

import hashlib
import json
import re

from apps.shared.inference import generate_rules as rules
from training import MODELS, ROOT, file_sha256
from training.bundle import POSE, detector_path, recognition_path

# One full 0.5% error budget per 200 plates. Blind OCR requires five such groups.
MINIMUM = {"blind": 1000, "end_to_end": 200}


def runtime(run, roles, models=MODELS):
    def engine(detector, primary, fallback):
        return dict(
            detector=file_sha256(detector),
            primary=file_sha256(primary),
            cnn_ctc=file_sha256(fallback),
            cnn_ctc_ref=file_sha256(reference),
        )

    for java, name in (
        (True, "apps/android/app/src/main/java/dev/higgs/lpr/engine/Rules.java"),
        (False, "apps/shared/inference/Rules.hpp"),
    ):
        if (ROOT.parent / name).read_text() != rules.generate(java):
            raise ValueError("Generated inference rules are stale")
    detector = detector_path(models)
    default, current = recognition_path(models)
    _, fallback = recognition_path(models, "cnn_ctc")
    _, reference = recognition_path(models, "cnn_ctc_ref")
    name, candidate = recognition_path(run / "models") if "recognition" in roles else (default, current)
    return dict(
        baseline=engine(detector, current, fallback),
        candidate=engine(
            run / "models" / POSE if "detector" in roles else detector,
            candidate,
            candidate if name == "cnn_ctc" else fallback,
        ),
        rules_sha256=file_sha256(ROOT.parent / "apps/shared/inference/generate_rules.py"),
        settings={field[0]: field[3] for field in rules.FIELDS},
    )


def observations(run, group):
    """A single row per unique target. Compare both engines against the same expected value."""
    path = run / (group + ".jsonl")
    ids = set()
    correct = before = 0
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            key = row["id"]
            if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{64}(:[0-9]+)?", key) or key in ids:
                raise ValueError(f"Invalid or duplicate sample ID in {group}")
            ids.add(key)
            expected = row["expected"]
            if not isinstance(expected, str) or not expected.strip() or not isinstance(row["predicted"], str):
                raise ValueError("Invalid plate evidence")
            correct += row["predicted"] == expected
            if group == "end_to_end":
                if not isinstance(row["baseline"], str):
                    raise ValueError("Missing baseline result")
                before += row["baseline"] == expected
    if len(ids) < MINIMUM[group]:
        raise ValueError(f"{group} needs at least {MINIMUM[group]} unique samples")
    if group == "end_to_end" and (not correct or not before or correct < before):
        raise ValueError("Empty or regressed end-to-end results")
    result = dict(sha256=digest.hexdigest(), plates=len(ids), exact=correct)
    if group == "end_to_end":
        result["baseline_exact"] = before
    return result
