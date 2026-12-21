"""Estimate character confusion from training predictions only."""

from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F

from training import ALPHABET


def rivals(scores, labels):
    """Highest-scoring alternative and signed logit margin at each position."""
    if not np.isfinite(scores).all():
        raise ValueError("Invalid mining scores")
    target = np.take_along_axis(scores, labels[..., None], axis=-1)[..., 0]
    other = scores.copy()
    np.put_along_axis(other, labels[..., None], -np.inf, axis=-1)
    return other.argmax(-1), target - other.max(-1)


def competition(labels, rival, margins):
    """Count unordered, nonblank near misses only. Avoid learning a list of registration numbers."""
    errors = (margins < 0).sum(axis=1)
    close = (margins < 2) & (margins >= -5) & (errors[:, None] <= 2)
    a, b = np.minimum(labels, rival), np.maximum(labels, rival)
    codes = a * len(ALPHABET) + b
    counts = Counter(codes[close & (a != 0)].tolist())
    pairs = {}
    for code, count in counts.most_common(24):
        if count < 10:
            break
        i, j = divmod(code, len(ALPHABET))
        pairs[ALPHABET[i] + ALPHABET[j]] = count
    frequent = np.isin(codes, [i for i, n in counts.most_common(24) if n >= 10])
    return close, frequent, pairs


class Focus:
    def __init__(self, labels, rival, margins):
        if not np.isfinite(margins).all() or np.any(labels == rival):
            raise ValueError("Expected finite scores and distinct competitors")
        close, frequent, pairs = competition(labels, rival, margins)
        hard = close.any(1)
        eight = labels[:, -1] != 0
        weight = np.where(eight, 1.5, 1.0)
        weight *= 1 + 0.25 * hard
        weight = weight[:, None] * (1 + 0.35 * close)
        self.weight = (weight / weight.mean()).astype("f")
        self.contrast = (self.weight * close * np.where(frequent, 0.30, 0.15)).astype("f")
        self.rival = rival
        self.summary = dict(
            eight=int(eight.sum()),
            wrong_slots=int((margins < 0).sum()),
            wrong_plates=int((margins < 0).any(1).sum()),
            hard_plates=int(hard.sum()),
            hard_slots=int(close.sum()),
            frequent_slots=int((frequent & close).sum()),
            unique_numbers=len(np.unique(labels, axis=0)),
            pairs=pairs,
        )

    def loss(self, main, aux, y, idx):
        w, contrast, rival = (
            torch.from_numpy(a[idx]).to(main.device).flatten()
            for a in (self.weight, self.contrast, self.rival)
        )
        scores = main.flatten(0, 1)
        ce = F.cross_entropy(scores, y, reduction="none")
        support = F.cross_entropy(aux.flatten(0, 1), y, reduction="none")
        selected = scores.gather(1, torch.stack((y, rival), dim=1))
        penalty = F.softplus(1 + selected[:, 1] - selected[:, 0])
        return (w * (ce + 0.35 * support) + contrast * penalty).mean()
