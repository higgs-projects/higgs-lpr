"""Reweight the two training pools separately by prefix and annotated colour."""

from collections import Counter

import numpy as np


def joint_weights(numbers, strata, real, alpha):
    if not 0 < alpha <= 1:
        raise ValueError("province_color.alpha must be in (0, 1]")
    keys = [(i < real, n[0], s.color) for i, (n, s) in enumerate(zip(numbers, strata, strict=True))]
    counts = Counter(keys)
    return np.array([counts[k] ** -alpha for k in keys])
