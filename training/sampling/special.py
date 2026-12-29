"""Extra visits for distinct special plates without increasing the epoch budget."""

import numpy as np


def replace_special(order, eligible, rows, special, ids, counts, cap, rng):
    """Replace ordinary visits within one province. Each distinct special number gets at most one."""
    slots = np.flatnonzero(eligible & ~special[order])
    candidates = rng.permutation(rows[special[rows]])
    _, indices = np.unique(ids[candidates], return_index=True)
    candidates = rng.permutation(candidates[indices])
    candidates = candidates[counts[ids[candidates]] < cap + 1]
    slots = rng.permutation(slots)[: len(candidates)]
    order[slots] = candidates[: len(slots)]
