"""Shared five-colour classifier for the low-resolution RGB view of either recognizer."""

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


def class_weights(labels):
    counts = labels[labels >= 0].bincount(minlength=len(COLORS)).float()
    return (counts.max().clamp_min(1) / counts.clamp_min(1)).pow(0.42)


def color_loss(scores, labels, weights):
    """Keep gradients unset on unlabelled batches so AdamW also skips decay and momentum."""
    if not (labels >= 0).any():
        return scores.new_zeros(())
    return F.cross_entropy(scores, labels.to(scores.device), weight=weights, ignore_index=-1)
