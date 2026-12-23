"""MobileViTv3, a visual adapter and a causal 8-character decoder for Chinese plates."""

import torch
from torch import nn
from torch.nn import functional as F

from training import ALPHABET, COLORS

from ..layers.transformer import Block
from ..weights import VisionRecognitionModel

SOS = len(ALPHABET)
EOS = 0
MAX_LENGTH = 8


def conv(source, width, size=1, stride=1, *, depthwise=False, activate=True):
    return nn.Sequential(
        nn.Conv2d(source, width, size, stride, size // 2, groups=source if depthwise else 1, bias=False),
        nn.BatchNorm2d(width),
        nn.SiLU() if activate else nn.Identity(),
    )


class InvertedResidual(nn.Module):
    def __init__(self, source, width, stride):
        super().__init__()
        hidden = 4 * source
        self.residual = stride == 1 and source == width
        self.layers = nn.Sequential(
            conv(source, hidden),
            conv(hidden, hidden, 3, stride, depthwise=True),
            conv(hidden, width, activate=False),
        )

    def forward(self, x):
        y = self.layers(x)
        return x + y if self.residual else y


class MobileViT(nn.Module):
    """Mix the four tokens of each 2 x 2 window and fuse with the local representation."""

    def __init__(self, channels, side, depth):
        super().__init__()
        self.side = side
        self.windows = (side + 1) // 2
        self.local = nn.Sequential(conv(channels, channels, 3, depthwise=True), conv(channels, 128))
        self.mix = nn.Sequential(*(Block(128, 4, 256) for _ in range(depth)))
        self.expand = conv(128, channels)
        self.fuse = conv(128 + channels, channels, activate=False)

    def forward(self, x):
        local = self.local(x)
        # Pad the odd final 7 x 7 grid by one row/column and crop it back after mixing.
        padded = local
        if self.side % 2:
            padded = torch.cat((padded, padded[:, :, -1:]), dim=2)
            padded = torch.cat((padded, padded[:, :, :, -1:]), dim=3)
        n = self.windows
        tokens = padded.reshape(-1, 128, n, 2, n, 2).permute(0, 2, 4, 3, 5, 1).reshape(-1, 4, 128)
        tokens = self.mix(tokens).reshape(-1, n, n, 2, 2, 128)
        mixed = tokens.permute(0, 5, 1, 3, 2, 4).reshape(-1, 128, 2 * n, 2 * n)
        return x + self.fuse(torch.cat((local, self.expand(mixed[:, :, : self.side, : self.side])), dim=1))


def encoder():
    return nn.Sequential(
        conv(3, 16, 3, 2),
        InvertedResidual(16, 32, 1),
        InvertedResidual(32, 64, 2),
        InvertedResidual(64, 64, 1),
        InvertedResidual(64, 64, 1),
        InvertedResidual(64, 128, 2),
        MobileViT(128, 28, 2),
        InvertedResidual(128, 256, 2),
        MobileViT(256, 14, 4),
        InvertedResidual(256, 320, 2),
        MobileViT(320, 7, 3),
    )


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(320, 256, 1)
        self.project = nn.Linear(256, 128)
        self.position = nn.Parameter(torch.randn(1, 49, 128) * 0.02)
        self.layers = nn.Sequential(*(Block(128, 8, 256) for _ in range(4)), nn.LayerNorm(128))

    def forward(self, features):
        visual = self.conv(features).flatten(2).transpose(1, 2)
        return self.layers(self.project(visual) + self.position)


class TextDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(SOS + 1, 128)
        self.position = nn.Parameter(torch.randn(1, MAX_LENGTH + 1, 128) * 0.02)
        self.layers = nn.ModuleList(Block(128, 4, 512, decoder=True) for _ in range(4))
        self.classifier = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, len(ALPHABET)))
        mask = torch.triu(torch.full((MAX_LENGTH + 1, MAX_LENGTH + 1), -1e4), diagonal=1)
        self.register_buffer("future", mask, persistent=False)

    def forward(self, memory, prefix):
        n = prefix.shape[1]
        x = self.embedding(prefix) + self.position[:, :n]
        for layer in self.layers:
            x = layer(x, mask=self.future[:n, :n], memory=memory)
        return self.classifier(x)

    def generate(self, memory):
        # A fixed loop permits ONNX export. Map EOS and all subsequent positions to blank.
        prefix = torch.full((memory.shape[0], 1), SOS, dtype=torch.long, device=memory.device)
        outputs = []
        ended = torch.zeros_like(prefix, dtype=torch.bool)
        for _ in range(MAX_LENGTH):
            scores = self(memory, prefix)[:, -1]
            scores = torch.where(ended, torch.zeros_like(scores), scores)
            outputs.append(scores)
            next_id = scores.argmax(-1, keepdim=True)
            ended = ended | (next_id == EOS)
            prefix = torch.cat((prefix, next_id), dim=1)
        return torch.stack(outputs, dim=1)


def text_loss(scores, labels):
    """Supervise exactly one EOS, including for eight-character numbers."""
    targets = F.pad(labels, (0, 1), value=EOS)
    lengths = (labels != 0).sum(1, keepdim=True)
    after_end = torch.arange(MAX_LENGTH + 1, device=labels.device)[None] > lengths
    return F.cross_entropy(scores.flatten(0, 1), targets.masked_fill(after_end, -100).flatten())


class TransLPRNet(VisionRecognitionModel):
    def __init__(self):
        super().__init__()
        self.encoder = encoder()
        self.adapter = Adapter()
        self.decoder = TextDecoder()
        self.color = nn.Linear(320, len(COLORS))

    def color_features(self, image):
        return self.encoder(image).mean((2, 3))

    def forward(self, image, labels=None, rectifier=None):
        if rectifier is not None:
            image = rectifier(image)
        visual = self.encoder(image)
        memory = self.adapter(visual)
        colors = self.color(visual.mean((2, 3)))
        if labels is None:
            return self.decoder.generate(memory), colors
        prefix = F.pad(labels, (1, 0), value=SOS)
        return self.decoder(memory, prefix), colors
