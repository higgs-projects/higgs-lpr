"""Auxiliary, training-only CTC and province supervision for the shared visual features."""

import torch
from torch import nn
from torch.nn import functional as F

from training import ALPHABET

# The first 31 nonblank symbols are mainland provincial abbreviations.
PROVINCES = ALPHABET[1 : ALPHABET.index("警")]


class AuxiliaryHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.sequence = nn.Sequential(
            nn.Conv2d(128, 128, (8, 1)), nn.SiLU(), nn.Conv2d(128, len(ALPHABET), (1, 3), padding=(0, 1))
        )
        self.province = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, len(PROVINCES)))

    def forward(self, visual, slots, targets):
        sequence = self.sequence(visual).squeeze(2).permute(2, 0, 1)
        device = sequence.device
        # The CPU CTC operation retains its gradient connection to the MPS network.
        compute = sequence.cpu() if device.type == "mps" else sequence
        labels = targets.to(compute.device)
        lengths = targets.ne(0).sum(1).cpu()
        ctc = F.ctc_loss(
            compute.log_softmax(2),
            labels,
            torch.full_like(lengths, len(sequence)),
            lengths,
            blank=0,
        )
        # Special plates without a provincial abbreviation give no province gradient.
        valid = (targets[:, 0] > 0) & (targets[:, 0] <= len(PROVINCES))
        y = torch.where(valid, targets[:, 0] - 1, -100).to(device)
        prefix = F.cross_entropy(self.province(slots[:, 0]), y, reduction="none")
        return ctc.to(device), prefix.sum() / valid.sum().clamp_min(1).to(device)
