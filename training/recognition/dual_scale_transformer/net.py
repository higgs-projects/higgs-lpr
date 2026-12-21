"""Dual-resolution plate recognition with an optional five-colour head."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from training import ALPHABET

from ..layers.backbone import ClearBackbone
from ..layers.blocks import ConvNormAct
from ..layers.color import ColorHead
from ..layers.spatial import SpatialHead
from .correction import CharacterCorrector
from .restoration import Restorer
from .rows import RowGate
from .supervision import AuxiliaryHeads

WIDTH = 384
DEPTH = 5
HEADS = 12


class Prediction(NamedTuple):
    characters: torch.Tensor
    auxiliary: torch.Tensor
    colors: torch.Tensor | None


def spatial_tokens(features):
    # Retain stroke peaks and spatial averages on a 4 x 20 grid.
    blocks = torch.cat((F.avg_pool2d(features, 4), F.max_pool2d(features, 4)), dim=1)
    return blocks.flatten(2).transpose(1, 2)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(WIDTH, WIDTH)
        self.memory = nn.Linear(WIDTH, WIDTH * 2)
        self.out = nn.Linear(WIDTH, WIDTH)

    def forward(self, query, memory, bias=0.0):
        def split(x):
            return x.reshape(x.shape[0], x.shape[1], HEADS, WIDTH // HEADS).transpose(1, 2)

        q = split(self.query(query))
        k, v = map(split, self.memory(memory).chunk(2, -1))
        weights = (q @ k.transpose(2, 3) * (WIDTH // HEADS) ** -0.5 + bias).softmax(-1)
        return self.out((weights @ v).transpose(1, 2).reshape_as(query))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attention = Attention()
        self.cross_attention = Attention()
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(WIDTH) for _ in range(3))
        self.ff = nn.Sequential(
            nn.Linear(WIDTH, 3 * WIDTH), nn.GELU(), nn.Dropout(0.1), nn.Linear(3 * WIDTH, WIDTH)
        )

    def forward(self, x, patches, bias):
        q = self.norm1(x)
        x = x + self.self_attention(q, q)
        x = x + self.cross_attention(self.norm2(x), patches, bias)
        return x + self.ff(self.norm3(x))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.patches = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, WIDTH))
        self.slots = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, WIDTH))
        self.queries = nn.Parameter(torch.randn(1, 8, WIDTH) * 0.15)
        self.position = nn.Parameter(torch.randn(1, 80, WIDTH) * 0.15)
        # Broad, monotone spatial prior. It never takes the true number or its length.
        columns = (torch.arange(20).repeat(4) + 0.5) / 20
        centers = (torch.arange(8) + 0.5) / 7.5
        self.register_buffer("bias", -0.5 * ((columns - centers[:, None]) / 0.112) ** 2)
        self.blocks = nn.ModuleList(Block() for _ in range(DEPTH))
        self.head = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, len(ALPHABET)))

    def forward(self, tokens, slots):
        patches = self.patches(tokens) + self.position
        keep = F.dropout(torch.ones_like(slots[:, :, :1]), p=0.10, training=self.training)
        x = self.queries + self.slots(slots) * keep
        for block in self.blocks:
            x = block(x, patches, self.bias)
        return self.head(x)


class DualScaleTransformer(nn.Module):
    """Both views inform OCR. The colour head reuses the small view's features."""

    def __init__(self, *, initial=None, with_color=True):
        super().__init__()
        self.trunk = ClearBackbone().eval()
        self.spatial = SpatialHead(len(ALPHABET)).eval()
        if initial is not None:
            state = torch.load(initial, map_location="cpu", weights_only=True)
            # Validate both visual modules strictly before adding the new decoder.
            self.load_state_dict({k: v for k, v in state.items() if k.startswith(("trunk.", "spatial."))})
        # Absorb fixed BN statistics once. All resulting convolution weights and biases train.
        for module in self.modules():
            if isinstance(module, ConvNormAct):
                module.conv = nn.utils.fuse_conv_bn_eval(module.conv, module.norm)
                module.norm = nn.Identity()
        self.requires_grad_(True)
        self.decoder = Decoder()
        self.row_gate = None
        self.supervision = None
        self.restorer = None
        self.corrector = None
        # Build after the decoder so the OCR baseline has identical initial parameters.
        self.color = ColorHead() if with_color else None
        if self.color is not None and initial is not None:
            self.color.load_state_dict(
                {k.removeprefix("color."): v for k, v in state.items() if k.startswith("color.")}
            )
        self.train()

    @classmethod
    def restore(cls, path, device="cpu"):
        """Restore a complete teacher without reading the initial visual weights."""
        state = torch.load(path, weights_only=True, map_location="cpu")
        model = cls(with_color=any(key.startswith("color.") for key in state))
        if any(key.startswith("row_gate.") for key in state):
            model.row_gate = RowGate().requires_grad_(False)
        if any(key.startswith("supervision.") for key in state):
            model.supervision = AuxiliaryHeads()
        if any(key.startswith("restorer.") for key in state):
            model.restorer = Restorer()
        if any(key.startswith("corrector.") for key in state):
            model.corrector = CharacterCorrector()
        model.load_state_dict(state)
        return model.to(device).eval()

    def forward(self, small, large, *, targets=None, details=False):
        if self.row_gate is not None:
            small, large = self.row_gate.route(small, large)
        if self.restorer is not None:
            small, large = self.restorer.restore(small, large)
        visual = self.trunk(small)
        slots = self.spatial.extract(visual)
        tokens = spatial_tokens(self.trunk(large))
        characters = self.decoder(tokens, slots)
        colors = self.color(self.color.features(small, visual)) if self.color is not None else None
        auxiliary = self.spatial(slots)
        scores = characters
        if self.corrector is not None:
            scores = self.corrector(characters, auxiliary, slots)
        prediction = Prediction(scores, auxiliary, colors)
        if details:
            return prediction, characters, small
        if targets is not None:
            return prediction, self.supervision(visual, slots, targets)
        return prediction
