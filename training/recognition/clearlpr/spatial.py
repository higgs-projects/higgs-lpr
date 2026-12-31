"""ClearLPR spatial attention and character classification."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvNormAct, SlotContextBlock


class CosineClassifier(nn.Module):
    """L2-normalized cosine classifier to eliminate majority-class weight norm bias."""

    def __init__(self, in_dim: int, num_classes: int, init_scale: float = 16.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, in_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x, p=2, dim=-1)
        w_norm = F.normalize(self.weight, p=2, dim=-1)
        return self.scale * F.linear(x_norm, w_norm)


class SpatialHead(nn.Module):
    """Eight spatial slots with a shared cosine classifier."""

    def __init__(self, classes, hidden=128):
        super().__init__()
        y, x = torch.meshgrid(torch.linspace(-1., 1., 8), torch.linspace(-1., 1., 40), indexing="ij")
        self.register_buffer("coord_grid", torch.stack([x, y], dim=0).unsqueeze(0))
        self.attn_conv1 = ConvNormAct(130, 96, kernel_size=3, stride=1)
        self.attn_conv2 = ConvNormAct(96, 96, kernel_size=3, stride=1, dilation=2)
        self.attn_proj = nn.Conv2d(96, 8, kernel_size=1, bias=True)
        self.slot_context = SlotContextBlock(128, hidden)
        self.classifier = CosineClassifier(128, classes)

    def pool(self, features):
        grid = self.coord_grid.expand(features.size(0), -1, -1, -1)
        hidden = self.attn_conv1(torch.cat((features, grid), 1))
        scores = self.attn_proj(self.attn_conv2(hidden))
        attention = scores.flatten(2).softmax(-1)
        return torch.bmm(attention, features.flatten(2).transpose(1, 2)), attention

    def extract(self, features):
        return self.pool(features)[0]

    def forward(self, slots):
        return self.classifier(self.slot_context(slots))
