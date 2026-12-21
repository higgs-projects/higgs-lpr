"""Second pass over uncertain characters. No target numbers are needed at inference."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from training import ALPHABET

from .layout import TYPES

CONFIDENCE = 0.97


def compare(counts, expected, raw, corrected):
    """Whole-number transitions on the very same image and OCR scores."""
    counts["raw_exact"] += int(raw == expected)
    if raw != corrected:
        counts["changed"] += 1
        if corrected == expected:
            counts["rescued"] += 1
        elif raw == expected:
            counts["spoiled"] += 1
        else:
            counts["changed_miss"] += 1


def type_prior(labels):
    """Smoothed position/type frequencies by plate length. No individual numbers or cities."""
    groups = TYPES[labels]
    eight = labels[:, -1] != 0
    values = np.empty((2, 8, 4), dtype=np.float32)
    for length in (0, 1):
        for pos in range(8):
            # For the last slot, using its own prediction to determine length would reinforce it.
            x = groups[:, pos] if pos == 7 else groups[eight == length, pos]
            counts = np.bincount(x, minlength=4) + 1
            values[length, pos] = np.log(counts / counts.max()).clip(-6, 0)
    return torch.from_numpy(values)


class CharacterCorrector(nn.Module):
    """Predict bounded logit adjustments from visual slots and adjacent predictions."""

    def __init__(self):
        super().__init__()
        self.register_buffer("prior", torch.zeros(2, 8, 4))
        self.register_buffer("types", torch.tensor(TYPES, dtype=torch.long))
        self.visual = nn.LayerNorm(128)
        self.encode = nn.Sequential(nn.Linear(128 + 2 * len(ALPHABET) + 4, 128), nn.GELU())
        self.context = nn.Sequential(
            nn.Conv1d(128, 128, 3, padding=1), nn.GELU(), nn.Conv1d(128, len(ALPHABET), 1)
        )
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)

    def forward(self, logits, auxiliary, slots):
        # Detach every input so raw and corrected predictions use exactly the same OCR.
        raw = logits.detach()
        p = raw.softmax(-1)
        seven = p[:, 7, :1].unsqueeze(1)
        prior = seven * self.prior[0] + (1 - seven) * self.prior[1]
        x = self.encode(
            torch.cat((self.visual(slots.detach()), p, auxiliary.detach().softmax(-1), prior), -1)
        )
        delta = self.context(x.transpose(1, 2)).transpose(1, 2)
        adjustment = 2.0 * delta.tanh() + 0.20 * prior.index_select(2, self.types)
        uncertain = p.amax(-1, keepdim=True) < CONFIDENCE
        return torch.where(uncertain, raw + adjustment, raw)

    @staticmethod
    def loss(corrected, raw, labels):
        mask = raw.detach().softmax(-1).amax(-1) < CONFIDENCE
        ce = F.cross_entropy(corrected.flatten(0, 1), labels.flatten(), reduction="none")
        return (ce * mask.flatten()).sum() / mask.sum().clamp_min(1)
