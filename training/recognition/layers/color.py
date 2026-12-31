"""ClearLPR colour head and its input features."""

import torch
from torch import nn
from torch.nn import functional as F

from training import COLORS


class ColorHead(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(128 + 12, 64), nn.ReLU(), nn.Dropout(0.12), nn.Linear(64, len(COLORS)))

    @staticmethod
    def features(rgb, visual):
        # Preserve absolute and relative channel intensities alongside the pooled trunk features.
        diff = rgb - rgb.mean(1, keepdim=True)
        return torch.cat(
            (
                visual.mean((2, 3)),
                rgb.mean((2, 3)),
                (rgb * rgb).mean((2, 3)),
                F.relu(diff).mean((2, 3)),
                F.relu(-diff).mean((2, 3)),
            ),
            1,
        )
