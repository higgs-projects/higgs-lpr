"""Audit greedy CTC on a deterministic, source-stratified CPU sample. Never fit the decoder."""

import argparse
import json
import random
from collections import Counter, defaultdict
from itertools import groupby, pairwise
from pathlib import Path

import cv2
import numpy as np

from training import file_sha256
from training.benchmark import load_image, targets
from training.data.library import official_index
from training.data.paths import settings
from training.inference import RecognitionModel, rectify
from training.recognition.layers import ctc
from training.recognition.sequence_metrics import sequence_counts


def path_score(logp, text):
    """Log sum of all CTC paths for a string, allowing skips only between distinct symbols."""
    states = np.zeros(len(text) * 2 + 1, dtype=int)
    states[1::2] = [ctc.SYMBOLS.index(ch) for ch in text]
    skip = np.zeros(len(states), dtype=bool)
    skip[2:] = (states[2:] != 0) & (states[2:] != states[:-2])
    score = np.full(len(states), -np.inf)
    score[0] = 0
    for step in logp:
        next_score = score.copy()
        next_score[1:] = np.logaddexp(next_score[1:], score[:-1])
        next_score[2:] = np.where(skip[2:], np.logaddexp(next_score[2:], score[:-2]), next_score[2:])
        score = next_score + step[states]
    return np.logaddexp.reduce(score[-2:])


def inspect(logits, expected, counts):
    ids = logits.argmax(1)
    greedy = ctc.decode(ids)
    reference = "".join(ctc.SYMBOLS[i] for i, _ in groupby(ids) if i)
    if greedy != reference:
        raise ValueError("CTC collapse disagrees with independent group-by implementation")
    counts["checked"] += 1
    counts["min_steps"] += len(expected) + sum(a == b for a, b in pairwise(expected))
    if not all(c in ctc.SYMBOLS[1:] for c in expected):
        counts["outside_vocabulary"] += 1
        return
    sequence_counts(counts, expected, greedy)
    counts["exact"] += int(greedy == expected)
    if expected != greedy:
        logp = logits.astype(np.float64)
        logp -= np.logaddexp.reduce(logp, axis=1, keepdims=True)
        better = path_score(logp, expected) > path_score(logp, greedy)
        counts["truth_scores_higher"] += int(better)
        counts["length_truth_scores_higher"] += int(better and len(expected) != len(greedy))


def sample_groups(root, key, limit, seed):
    index = official_index(root, key)
    protocol = json.loads((root / "benchmarks" / f"{key}.json").read_bytes())
    if file_sha256(index) != protocol["index_sha256"]:
        raise ValueError("Unexpected source index")
    rng = random.Random(seed)
    groups = defaultdict(list)
    sizes = Counter()
    with index.open() as stream:
        for row in map(json.loads, stream):
            if row["origin_split"] != protocol["origin_split"]:
                continue
            subset = row["subset"]
            sizes[subset] += 1
            if len(groups[subset]) < limit:
                groups[subset].append(row)
            elif (i := rng.randrange(sizes[subset])) < limit:
                groups[subset][i] = row
    if dict(sizes) != protocol["groups"]:
        raise ValueError("Source groups changed")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-subset", type=int, default=128)
    parser.add_argument("--seed", type=int, default=3912)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    root = settings().root
    model = RecognitionModel(args.models, recognizer="svtr", threads=1)
    if model.alphabet != ctc.SYMBOLS:
        raise ValueError("Incompatible CTC alphabet")
    report = dict(sha256=file_sha256(model.path), seed=args.seed, per_subset=args.per_subset, groups={})
    args.output.parent.mkdir(exist_ok=True, parents=True)
    for key in ("cblprd", "ccpd2019", "ccpd2020", "crpd"):
        for subset, rows in sample_groups(root, key, args.per_subset, args.seed).items():
            counts = Counter(images=len(rows))
            for row in rows:
                image = load_image(root, key, row)
                base, valid = targets(row, image)
                counts["excluded"] += base["plates"] - len(valid)
                for expected, corners in valid:
                    crop = image if corners is None else rectify(image, corners, model.size)
                    x = ctc.normalize(crop)[None]
                    logits = model.net.run(None, {model.input_name: x})[0][0]
                    if logits.shape != (model.steps, len(ctc.SYMBOLS)) or not np.isfinite(logits).all():
                        raise ValueError("Invalid SVTR output")
                    inspect(logits, expected, counts)
            name = f"{key}/{subset}"
            report["groups"][name] = counts
            print(name, dict(counts), flush=True)
            tmp = args.output.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, indent=2))
            tmp.replace(args.output)


if __name__ == "__main__":
    main()
