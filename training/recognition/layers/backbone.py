"""ClearLPR convolutional feature extractor."""

from torch import nn

from .blocks import ContextResBlock, ConvNormAct, ResBlock


class ClearBackbone(nn.Sequential):
    """Map 64 × 160 RGB input to 128 channels at 8 × 40, preserving the original layer indices."""

    def __init__(self, layers=None):
        # nn.Sequential slices pass their original named layers to this constructor.
        if layers is not None:
            super().__init__(layers)
            return
        super().__init__(
            ConvNormAct(3, 32, kernel_size=3, stride=1),
            ConvNormAct(32, 36, kernel_size=3, stride=2),
            ResBlock(36, 56, stride=(2, 2)),
            ResBlock(56, 56, stride=1),
            ResBlock(56, 96, stride=(2, 1)),
            ResBlock(96, 96, stride=1),
            ResBlock(96, 128, stride=1),
            ContextResBlock(128),
        )
