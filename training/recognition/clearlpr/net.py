"""A ClearLPR recognizer with a joint character and colour readout."""

import torch
import torch.nn as nn

from training import ALPHABET

from .. import cpu_state
from ..layers.color import ColorHead
from .backbone import ClearBackbone
from .blocks import SlotContextBlock
from .spatial import SpatialHead


def spatial_state(path):
    """Map the original ClearLPR checkpoint without changing its bytes or adding a colour prior."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "model" not in checkpoint:
        return checkpoint
    if checkpoint.get("vocab_chars") != ["<blank>", *ALPHABET[1:]]:
        raise ValueError("Unexpected ClearLPR alphabet or blank index")
    names = {"backbone": "trunk", "spatial_head": "spatial"}
    state = {}
    for key, tensor in checkpoint["model"].items():
        prefix, _, name = key.partition(".")
        if prefix == "aux_ctc":
            continue
        if prefix not in names:
            raise ValueError(f"Unexpected ClearLPR layer: {key}")
        state[f"{names[prefix]}.{name}"] = tensor
    return state


class ClearLPRReference(nn.Module):
    """Number-only inference with the original eight slots and cosine classifier."""

    def __init__(self, hidden=128):
        super().__init__()
        self.trunk = ClearBackbone()
        self.spatial = SpatialHead(len(ALPHABET), hidden)

    @classmethod
    def restore(cls, path, device="cpu"):
        state = spatial_state(path)
        model = cls(hidden=state["spatial.slot_context.conv1.conv.weight"].shape[0])
        model.load_state_dict(state, strict=True)
        return model.to(device).eval()

    def forward(self, x):
        return self.spatial(self.spatial.extract(self.trunk(x)))


class ClearLPR(ClearLPRReference):
    """Share visual features between eight character predictions and the five-colour head."""

    def __init__(self, hidden=128):
        super().__init__(hidden)
        self.color = ColorHead()

    @classmethod
    def restore(cls, path, device="cpu", *, require_color=False):
        state = spatial_state(path)
        model = cls(hidden=state["spatial.slot_context.conv1.conv.weight"].shape[0])
        if not any(key.startswith("color.") for key in state):
            if require_color:
                raise ValueError(
                    "Original ClearLPR has no colour head. Train the five-colour head before export."
                )
            state.update({f"color.{k}": v for k, v in model.color.state_dict().items()})
        model.load_state_dict(state)
        return model.to(device).eval()

    def save(self, path):
        torch.save(cpu_state(self), path)

    def forward_text(self, x):
        return super().forward(x)

    def color_features(self, x):
        return self.color.features(x, self.trunk(x))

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
