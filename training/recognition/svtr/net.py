"""SVTR-T for 168 x 48 BGR plates with CTC readout and a five-colour head."""

import torch
from torch import nn

from training import COLORS

from .. import cpu_state
from ..layers.ctc import SYMBOLS
from .transformer import Block


def local_mask(height, width):
    """Sliding 7 x 11 neighbourhood, with no wrap-around across rows."""
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    y, x = y.flatten(), x.flatten()
    outside = ((y[:, None] - y).abs() > 3) | ((x[:, None] - x).abs() > 5)
    return outside.float() * -1e4


def conv(source, width, stride):
    return nn.Sequential(nn.Conv2d(source, width, 3, stride, 1, bias=False), nn.BatchNorm2d(width), nn.GELU())


class Stage(nn.Module):
    def __init__(self, width, height, heads, depth, local):
        super().__init__()
        self.local = local
        self.layers = nn.ModuleList(Block(width, heads, width * 4) for _ in range(depth))
        self.register_buffer("mask", local_mask(height, 42) if local else None, persistent=False)

    def forward(self, feature):
        tokens = feature.flatten(2).transpose(1, 2)
        for i, block in enumerate(self.layers):
            tokens = block(tokens, self.mask if i < self.local else None)
        return tokens.transpose(1, 2).reshape_as(feature)


class SVTR(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv(3, 32, 2), conv(32, 64, 2))
        self.position = nn.Parameter(torch.randn(1, 64, 12, 42) * 0.02)
        self.stages = nn.Sequential(
            Stage(64, 12, 2, 3, 3),
            conv(64, 128, (2, 1)),
            Stage(128, 6, 4, 6, 3),
            conv(128, 256, (2, 1)),
            Stage(256, 3, 8, 3, 0),
        )
        self.text = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 192),
            nn.Hardswish(),
            nn.Dropout(0.1),
            nn.Linear(192, len(SYMBOLS)),
        )
        self.color = nn.Linear(256, len(COLORS))

    def sequence(self, image):
        features = self.stages(self.stem(image) + self.position)
        return features.mean(dim=2).transpose(1, 2)

    def forward_text(self, image):
        return self.text(self.sequence(image))

    def color_features(self, image):
        return self.sequence(image).mean(dim=1)

    def readout(self, sequence):
        return self.text(sequence), self.color(sequence.mean(dim=1))

    def forward(self, image):
        return self.readout(self.sequence(image))

    @classmethod
    def metadata(cls):
        return dict(network="svtr", alphabet=SYMBOLS, colors=COLORS)

    def save(self, path):
        torch.save(dict(state_dict=cpu_state(self), **self.metadata()), path)

    @classmethod
    def restore(cls, path, device="cpu"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if any(checkpoint.get(k) != v for k, v in cls.metadata().items()):
            raise ValueError(f"Incompatible {cls.__name__} network or label order")
        model = cls()
        model.load_state_dict(checkpoint["state_dict"])
        return model.to(device).eval()
