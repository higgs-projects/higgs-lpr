"""Learn four corners, then invert a planar projection for differentiable sampling."""

import torch
from torch import nn
from torch.nn import functional as F


def sampling_grid(corners, height, width):
    """Unit-square to quadrilateral homography. Corners are TL, TR, BR, BL in [-1,1] space."""
    tl, tr, br, bl = corners.unbind(1)
    a, b = tr - br, bl - br
    diff = tl - tr + br - bl

    def cross(x, y):
        return x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]

    det = cross(a, b)
    # The regressor's bounded offsets keep all four corners convex.
    g = (cross(diff, b) / det.clamp_max(-1e-6)).view(-1, 1, 1, 1)
    h = (cross(a, diff) / det.clamp_max(-1e-6)).view(-1, 1, 1, 1)
    opts = dict(device=corners.device, dtype=corners.dtype)
    u = torch.linspace(0, 1, width, **opts).view(1, 1, width, 1)
    v = torch.linspace(0, 1, height, **opts).view(1, height, 1, 1)
    origin = tl[:, None, None]
    dx = (1 + g) * tr[:, None, None] - origin
    dy = (1 + h) * bl[:, None, None] - origin
    return (origin + dx * u + dy * v) / (1 + g * u + h * v).clamp_min(1e-6)


def warp(image, corners):
    grid = sampling_grid(corners, *image.shape[-2:])
    return bilinear(image, grid)


def bilinear(image, grid):
    """Align corners and replicate edges, including backward on MPS without grid_sample."""
    batch, channels, height, width = image.shape
    x, y = grid.clamp(-1, 1).unbind(-1)
    x, y = (x + 1) * ((width - 1) / 2), (y + 1) * ((height - 1) / 2)
    left, top = x.floor(), y.floor()
    dx, dy = (x - left).unsqueeze(1), (y - top).unsqueeze(1)
    left, top = left.long(), top.long()
    right, bottom = (left + 1).clamp_max(width - 1), (top + 1).clamp_max(height - 1)
    pixels = image.flatten(2)

    def sample(i, j):
        index = (j * width + i).reshape(batch, 1, -1).expand(-1, channels, -1)
        return pixels.gather(2, index).reshape(batch, channels, *grid.shape[1:3])

    upper = torch.lerp(sample(left, top), sample(right, top), dx)
    lower = torch.lerp(sample(left, bottom), sample(right, bottom), dx)
    return torch.lerp(upper, lower, dy)


class CornerRegressor(nn.Module):
    """TransLPRNet Table 3. Output normalized source coordinates in project corner order."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 32, 3),
            nn.MaxPool2d(2),
            nn.LeakyReLU(0.1),
            nn.Conv2d(32, 32, 5),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.Conv2d(128, 64, 1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.MaxPool2d(3, 3),
            nn.LeakyReLU(0.1),
            nn.Flatten(),
            nn.Linear(896, 2084),
            nn.LeakyReLU(0.1),
            nn.Linear(2084, 32),
            nn.LeakyReLU(0.1),
            nn.Linear(32, 8),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)
        self.register_buffer("square", torch.tensor([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]))

    def forward(self, image):
        delta = self.layers(image).reshape(-1, 4, 2).tanh()
        return self.square + 0.49 * delta


class PTN(nn.Module):
    def __init__(self):
        super().__init__()
        self.corners = CornerRegressor()

    def forward(self, image, *, details=False):
        small = F.interpolate(image, (24, 94), mode="bilinear", align_corners=True)
        points = self.corners(small)
        corrected = warp(image, points)
        return (corrected, points) if details else corrected

    @classmethod
    def restore(cls, path, device="cpu"):
        model = cls()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return model.to(device).eval()
