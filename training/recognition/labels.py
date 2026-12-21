"""Encode and decode eight character positions. Index zero is padding."""

import numpy as np
import torch

from training import ALPHABET


def targets(numbers):
    return torch.tensor([[ALPHABET.index(c) for c in number] + [0] * (8 - len(number)) for number in numbers])


def truth(labels):
    return np.array(["".join(ALPHABET[i] for i in row if i) for row in labels])


def decode(scores):
    return truth(scores.argmax(-1))
