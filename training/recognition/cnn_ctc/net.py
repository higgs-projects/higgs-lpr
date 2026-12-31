"""Fully convolutional sequence recognizer compatible with we0091234's plate_color checkpoint."""

import torch
from torch import nn

from training import COLORS

from .. import cpu_state
from ..layers.ctc import ORIGINAL, SYMBOLS

CHANNELS = (8, 8, 16, 16, "M", 32, 32, "M", 48, 48, "M", 64, 128)


def backbone():
    layers = []
    channels = 3
    for i, width in enumerate(CHANNELS):
        if width == "M":
            layers.append(nn.MaxPool2d(3, 2, ceil_mode=True))
        else:
            conv = nn.Conv2d(channels, width, 3, padding=1) if i else nn.Conv2d(channels, width, 5)
            layers.extend((conv, nn.BatchNorm2d(width), nn.ReLU(inplace=True)))
            channels = width
    return nn.Sequential(*layers)


class CNNCTCReference(nn.Module):
    """Upstream plate_color network. Preserve the original 78 logits and five colours."""

    alphabet = ORIGINAL

    def __init__(self):
        super().__init__()
        self.trunk = backbone()
        self.pool = nn.MaxPool2d((5, 2), 1, (0, 1))
        self.text = nn.Conv2d(128, len(self.alphabet), 1)
        self.color = nn.Sequential(
            nn.Conv2d(128, 12, 3, stride=2),
            nn.BatchNorm2d(12),
            nn.ReLU(inplace=True),
            nn.Conv2d(12, len(COLORS), 1),
            nn.BatchNorm2d(len(COLORS)),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

    def color_features(self, image):
        return self.trunk(image)

    def forward_text(self, image):
        return self.read_text(self.trunk(image))

    def forward(self, image):
        visual = self.trunk(image)
        return self.read_text(visual), self.color(visual)

    def read_text(self, visual):
        logits = self.text(self.pool(visual)).squeeze(2).transpose(1, 2)
        return logits.contiguous()

    @classmethod
    def restore(cls, path, device="cpu"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = cls()
        state = checkpoint["state_dict"]
        if "cfg" in checkpoint:
            if tuple(checkpoint["cfg"]) != CHANNELS:
                raise ValueError("Unexpected upstream CTC backbone")
            state = convert_upstream(state, extend=cls.alphabet != ORIGINAL)
        elif checkpoint["alphabet"] != cls.alphabet or checkpoint["colors"] != COLORS:
            raise ValueError("Incompatible CNNCTC label order")
        model.load_state_dict(state, strict=True)
        return model.to(device).eval()


class CNNCTC(CNNCTCReference):
    """Fine-tuning variant with eight additional symbols, retaining the original IDs."""

    alphabet = SYMBOLS

    def save(self, path):
        torch.save(dict(state_dict=cpu_state(self), alphabet=self.alphabet, colors=COLORS), path)


def convert_upstream(state, *, extend):
    """Translate the public layer names and add low-priority rows for extra training symbols."""
    names = {
        "feature": "trunk",
        "newCnn": "text",
        "conv1": "color.0",
        "bn1": "color.1",
        "color_classifier": "color.3",
        "color_bn": "color.4",
    }
    converted = {}
    for key, tensor in state.items():
        name, suffix = key.split(".", 1)
        if name == "newCnn" and extend:
            if len(tensor) != len(ORIGINAL):
                raise ValueError("Unexpected upstream CTC alphabet size")
            # Start below the maximum original logit for every feature vector.
            extra = tensor.mean(0, keepdim=True).expand(len(SYMBOLS) - len(ORIGINAL), *tensor.shape[1:])
            tensor = torch.cat((tensor, extra - 10 if suffix == "bias" else extra))
        converted[f"{names[name]}.{suffix}"] = tensor
    return converted
