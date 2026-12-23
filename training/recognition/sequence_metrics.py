"""Whole-number diagnostics. Counts are per plate, including runs longer than two."""

from itertools import pairwise


def repeated(text):
    return any(a == b for a, b in pairwise(text))


def extra_copy(longer, shorter):
    """The two numbers differ only by one additional copy of an adjacent character."""
    return len(longer) == len(shorter) + 1 and any(
        a == b and longer[:i] + longer[i + 1 :] == shorter for i, (a, b) in enumerate(pairwise(longer))
    )


def sequence_counts(counts, expected, predicted):
    length, got = len(expected), len(predicted)
    same = expected == predicted
    group = "repeat" if repeated(expected) else "no_repeat"
    counts[f"length_{length}"] += 1
    counts[f"exact_{length}"] += int(same)
    counts[group] += 1
    counts[f"{group}_exact"] += int(same)
    counts["prefix_correct"] += int(expected[:1] == predicted[:1])
    counts["suffix_correct"] += int(expected[1:] == predicted[1:])
    if got != length:
        counts[f"{group}_wrong_length"] += 1
        counts["too_short" if got < length else "too_long"] += 1
        key = f"{length}_to_{got}" if (length, got) in ((7, 8), (8, 7)) else "other_length"
        counts[key] += 1
        counts["lost_repeat"] += int(extra_copy(expected, predicted))
        counts["added_repeat"] += int(extra_copy(predicted, expected))
