"""Training-only adaptation of SVTRv2 semantic guidance for seven/eight-character plates."""

import torch
from torch import nn
from torch.nn import functional as F

from ..layers.ctc import SYMBOLS
from ..layers.transformer import Attention


def neighbors(labels):
    """Return [batch, side, position, distance] with the center excluded on both sides."""
    padded = F.pad(labels, (3, 3))
    length = labels.size(1)
    left = torch.stack([padded[:, i : i + length] for i in (2, 1, 0)], dim=-1)
    right = torch.stack([padded[:, i : i + length] for i in (4, 5, 6)], dim=-1)
    return torch.stack((left, right), dim=1)


class SemanticGuidance(nn.Module):
    """Read the same 42 visual tokens from left and right context queries independently."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(len(SYMBOLS), 32, padding_idx=0)
        self.context = nn.Linear(3 * 32, 128)
        self.position = nn.Parameter(torch.randn(1, 2, 8, 128) * 0.02)
        self.visual = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 128))
        self.attend = Attention(128, 4)
        self.classifier = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, len(SYMBOLS)))

    def forward(self, sequence, labels):
        context = self.embedding(neighbors(labels)).flatten(-2)
        queries = self.context(context) + self.position
        # Only the attention weights depend on text. The classifier sees visual values alone.
        features = self.attend(queries.flatten(1, 2), self.visual(sequence))
        return self.classifier(features).reshape(-1, 2, 8, len(SYMBOLS))

    def loss(self, sequence, numbers):
        rows = [[SYMBOLS.index(c) for c in number.ljust(8, "#")] for number in numbers]
        labels = torch.tensor(rows, device=sequence.device)
        logits = self(sequence, labels)
        return F.cross_entropy(logits.flatten(0, 2), labels.repeat(1, 2).flatten(), ignore_index=0)
