"""Soft prior trained on sequences of character types, never regions or specific numbers."""

import json

import numpy as np

from training import ALPHABET

BONUS = 0.25


def symbol_type(char):
    if char == "#":
        return 0
    if char.isdigit():
        return 1
    if char.isascii():
        return 2
    return 3


TYPES = np.asarray([symbol_type(c) for c in ALPHABET])


class Layout:
    def __init__(self, patterns, counts):
        self.patterns = np.asarray(patterns, dtype=int)
        self.counts = np.asarray(counts, dtype=int)
        if (
            self.patterns.shape != (len(self.counts), 8)
            or not len(self.counts)
            or np.any((self.patterns < 0) | (self.patterns > 3))
            or np.any(self.counts <= 0)
        ):
            raise ValueError("Invalid training layout counts")
        self.bonus = np.log1p(self.counts)

    @classmethod
    def fit(cls, labels):
        return cls(*np.unique(TYPES[labels], axis=0, return_counts=True))

    @classmethod
    def load(cls, path):
        return cls(**json.loads(path.read_bytes()))

    def save(self, path):
        path.write_text(json.dumps(dict(patterns=self.patterns.tolist(), counts=self.counts.tolist())) + "\n")

    def read(self, logits, weight=BONUS):
        raw = logits.argmax(-1)
        if weight == 0:
            return raw
        max_by_type = []
        for t in range(4):
            members = np.flatnonzero(TYPES == t)
            max_by_type.append(members[logits[:, :, members].argmax(-1)])
        top = np.stack(max_by_type, axis=2)
        values = np.take_along_axis(logits, top, axis=-1)
        relative = values - values.max(-1, keepdims=True)
        scores = sum(relative[:, i, self.patterns[:, i]] for i in range(8)) + weight * self.bonus
        best = scores.argmax(1)
        # Unseen layouts remain possible. The unconstrained answer has zero relative score.
        accepted = scores[np.arange(len(raw)), best] > 0
        result = np.take_along_axis(top, self.patterns[best, :, None], axis=-1).squeeze(-1)
        return np.where(accepted[:, None], result, raw)
