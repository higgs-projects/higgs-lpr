"""A ClearLPR recognizer with a joint character and colour readout."""

import torch
import torch.nn as nn

from training import ALPHABET

from ..layers.backbone import ClearBackbone
from ..layers.blocks import SlotContextBlock
from ..layers.color import ColorHead
from ..layers.spatial import SpatialHead


class SpatialAttention(nn.Module):
    """One plate crop produces eight character distributions and one colour prediction."""

    def __init__(self, hidden=128):
        super().__init__()
        self.trunk = ClearBackbone()
        self.spatial = SpatialHead(len(ALPHABET), hidden)
        self.color = ColorHead()

    @classmethod
    def restore(cls, path, device="cpu"):
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(hidden=state["spatial.slot_context.conv1.conv.weight"].shape[0])
        model.load_state_dict(state)
        return model.to(device).eval()

    def extract(self, x):
        f = self.trunk(x)
        return self.spatial.extract(f), self.color.features(x, f)

    def classify(self, slots, colors):
        return self.spatial(slots), self.color(colors)

    def forward(self, x):
        return self.classify(*self.extract(x))


@torch.no_grad()
def widen_context(model, hidden):
    """Preserve the initial function. New features have zero outgoing weights."""
    old = model.spatial.slot_context
    width = old.conv1.conv.out_channels
    if hidden == width:
        return
    if hidden < width:
        raise ValueError(f"Cannot reduce context width from {width} to {hidden}")
    new = SlotContextBlock(128, hidden).to(old.conv1.conv.weight)
    for name, value in old.conv1.state_dict().items():
        dest = new.conv1.state_dict()[name]
        if value.ndim:
            dest[:width].copy_(value)
        else:
            dest.copy_(value)
    new.conv2.conv.weight.zero_()
    new.conv2.conv.weight[:, :width].copy_(old.conv2.conv.weight)
    new.conv2.norm.load_state_dict(old.conv2.norm.state_dict())
    model.spatial.slot_context = new.train(old.training)
