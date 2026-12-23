"""Validation on unmodified crops, with paired gains and regressions against ClearLPR."""

from collections import Counter

import numpy as np

from training.recognition.sequence_metrics import sequence_counts


def score_split(numbers, guesses, sources, quality, reference):
    exact = numbers == guesses
    first = np.array([n[0] == g[:1] for n, g in zip(numbers, guesses, strict=True)])
    rest = np.array([n[1:] == g[1:] for n, g in zip(numbers, guesses, strict=True)])
    lengths = np.char.str_len(numbers)
    length_ok = lengths == np.char.str_len(guesses)
    original = numbers == reference

    def counts(mask):
        return dict(
            plates=int(mask.sum()),
            exact=int(exact[mask].sum()),
            prefix_correct=int(first[mask].sum()),
            suffix_correct=int(rest[mask].sum()),
            length_correct=int(length_ok[mask].sum()),
            fixed=int((mask & exact & ~original).sum()),
            regressed=int((mask & ~exact & original).sum()),
        )

    sequence = Counter()
    for expected, predicted in zip(numbers, guesses, strict=True):
        sequence_counts(sequence, expected, predicted)
    prefixes = np.array([n[0] for n in numbers])
    wan = prefixes == "皖"
    return dict(
        **counts(np.ones(len(numbers), dtype=bool)),
        sequence=dict(sequence),
        sources={str(s): counts(sources == s) for s in np.unique(sources)},
        source_length={
            f"{s}/{length}": counts((sources == s) & (lengths == length))
            for s in np.unique(sources)
            for length in np.unique(lengths[sources == s])
        },
        prefixes={str(p): counts(prefixes == p) for p in np.unique(prefixes)},
        quality={
            f"{k}/{label}": counts(flags & group)
            for k, flags in quality.items()
            for label, group in (("皖", wan), ("非皖", ~wan))
        },
    )


def selection_score(val, dev):
    """Predeclared validation-only objective. No official or internal test inputs."""

    def macro(groups):
        return float(np.mean([g["exact"] / g["plates"] for g in groups.values() if g["plates"]]))

    return 0.5 * val["exact"] / val["plates"] + 0.25 * macro(dev["sources"]) + 0.25 * macro(dev["quality"])


def measure(index, quality, rows, guesses, reference):
    result = {}
    for part in ("val", "dev"):
        mask = index["split"][rows] == part
        selected = rows[mask]
        result[part] = score_split(
            index["numbers"][selected],
            guesses[mask],
            index["sources"][selected],
            {k: v[selected] for k, v in quality.items()},
            reference[mask],
        )
    val = result["val"]
    return dict(**result, exact=val["exact"], plates=val["plates"], score=selection_score(**result))
