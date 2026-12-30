"""Audit a particular OCR export against custom. Store matches, not private plate text."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from training import file_sha256
from training.artifacts import read, write_json

from .manifest import REF_SCHEMA, canonical_number, manifest_rows, number_id
from .paths import settings

STAGES = ("train", "val", "tuning")


def digest(value):
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("Expected a SHA-256 digest")
    return value


def inventory(rows):
    """Only identities matter here. Correcting lighting must not invalidate an audit."""
    return {
        row["sha256"]: sorted(number_id(canonical_number(p["number"])) for p in row["plates"])
        for row in rows
        if row["plates"]
    }


def scope(ids):
    return hashlib.sha256(json.dumps(ids, sort_keys=True).encode()).hexdigest()


def path_for(root, model):
    return root / "metadata/history" / f"{digest(model)}.json"


def matches(ids, images, numbers, *, evidence, complete):
    return dict(
        images=sorted(images.intersection(ids)),
        numbers=sorted(numbers.intersection(n for group in ids.values() for n in group)),
        evidence=evidence,
        complete=complete,
    )


def scan(ids, files, stage):
    """Input manifests must include inherited weights and development/selection data."""
    images, numbers, evidence = set(), set(), []
    for path in files:
        detail = dict(file=path.name, sha256=file_sha256(path))
        with path.open("rb") as stream:
            first = json.loads(next(stream, b"{}"))
            stream.seek(0)
            if first.get("schema") == REF_SCHEMA:
                if path.name != "labels.jsonl" or path.parent.parent.name != "recognition":
                    raise ValueError("OCR history requires the original paired manifests")
                parent = path.parents[2] / "detection" / path.parent.name / "labels.jsonl"
                detail["scene_sha256"] = file_sha256(parent)
                rows = manifest_rows(path.parent, path.parent.name)
            else:
                rows = map(json.loads, stream)
            count = 0
            for row in rows:
                if stage != "tuning" and row.get("split") not in (
                    ("train",) if stage == "train" else ("val", "dev")
                ):
                    raise ValueError(f"Wrong split for {stage}: {path}")
                images.add(digest(row["sha256"]))
                if "scene_sha256" in row:
                    images.add(digest(row["scene_sha256"]))
                for plate in row["plates"]:
                    if plate.get("number"):
                        numbers.add(number_id(canonical_number(plate["number"])))
                    else:
                        numbers.add(digest(plate["number_sha256"]))
                count += 1
        if not count:
            raise ValueError(f"Empty history: {path}")
        evidence.append(dict(**detail, rows=count))
    return matches(ids, images, numbers, evidence=evidence, complete=True)


def audit(root, rows, model, blocked):
    """Return per-image decisions. Missing evidence never certifies independence."""
    ids = inventory(rows)
    key = scope(ids)
    path = path_for(root, model) if model else None
    raw = path.read_bytes() if path and path.exists() else None
    history = json.loads(raw) if raw is not None else {}
    if history and (history.get("model_sha256") != model or history.get("version") != 1):
        raise ValueError("Incorrect custom model history")
    current = history.get("scope_sha256") == key
    missing, hits, counts = [], set(), {}
    for stage in STAGES:
        part = history.get(stage)
        if not part or not current or part.get("complete") is not True or not part.get("evidence"):
            missing.append(stage)
        if not part:
            continue
        images = set(map(digest, part["images"]))
        numbers = set(map(digest, part["numbers"]))
        matched = {sha for sha, group in ids.items() if sha in images or numbers.intersection(group)}
        counts[stage] = len(matched)
        hits.update(matched)
    # An overlapping plate excludes its whole scene, including other views of its siblings.
    excluded = {number_id(n) for n in blocked}
    while True:
        size = len(excluded)
        for sha, group in ids.items():
            if sha in hits or excluded.intersection(group):
                hits.add(sha)
                excluded.update(group)
        if len(excluded) == size:
            break
    decisions = {sha: ("diagnostic" if sha in hits else "unverified" if missing else "test") for sha in ids}
    return decisions, dict(
        model_sha256=model,
        scope_sha256=key,
        history_sha256=hashlib.sha256(raw).hexdigest() if raw is not None else None,
        current=current,
        missing=missing,
        matches=counts,
        roles=Counter(decisions.values()),
    )


def main():
    from .custom import test_catalog

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=settings().root)
    parser.add_argument("--model", type=Path, required=True, help="exact ONNX export")
    parser.add_argument(
        "--train", action="append", type=Path, help="all train manifests including parent weights"
    )
    parser.add_argument("--val", action="append", type=Path, help="validation and dev manifests")
    tuning = parser.add_mutually_exclusive_group()
    tuning.add_argument(
        "--tuning", action="append", type=Path, help="data used for tuning or model selection"
    )
    tuning.add_argument("--no-tuning", action="store_true", help="confirm no other samples informed tuning")
    args = parser.parse_args()
    root = settings(root=args.root).tasks["custom"]
    model = file_sha256(args.model)
    if args.train or args.val or args.tuning or args.no_tuning:
        if not (args.train and args.val and (args.tuning or args.no_tuning)):
            parser.error("Provide all stages, or omit them to inspect the existing audit")
        ids = inventory(test_catalog(root)[1])
        history = dict(version=1, model_sha256=model, scope_sha256=scope(ids))
        for stage in STAGES:
            history[stage] = scan(ids, getattr(args, stage) or [], stage)
        if args.no_tuning:
            history["tuning"]["evidence"] = ["confirmed-no-additional-tuning"]
        path = path_for(root, model)
        if path.exists():
            old = read(path)
            if old.get("version") != 1 or old.get("model_sha256") != model:
                raise ValueError("Incorrect custom model history")
            for key in ("run", "run_sha256"):
                if key in old:
                    history[key] = old[key]
            for stage in STAGES:
                for item in old.get(stage, {}).get("evidence", []):
                    if item not in history[stage]["evidence"]:
                        history[stage]["evidence"].append(item)
                for field in ("images", "numbers"):
                    history[stage][field] = sorted(
                        set(history[stage][field]).union(old.get(stage, {}).get(field, []))
                    )
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, history)
    print(json.dumps(test_catalog(root, model=model)[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
