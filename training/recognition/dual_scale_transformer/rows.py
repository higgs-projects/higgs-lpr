"""An image-only gate for converting stacked characters into reading order."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import tensor


def flatten_rows(x):
    height, width = x.shape[2:]
    top = x[:, :, height // 16 : round(0.45 * height), round(0.23 * width) : round(0.77 * width)]
    bottom = x[:, :, round(0.40 * height) : round(0.94 * height), width // 20 : width - width // 20]
    cut = width // 3
    return torch.cat(
        [
            F.interpolate(top, (height, cut), mode="bilinear", align_corners=False),
            F.interpolate(bottom, (height, width - cut), mode="bilinear", align_corners=False),
        ],
        dim=3,
    )


class RowGate(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.AvgPool2d(2),
            nn.Conv2d(3, 16, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(16, 24, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(24, 32, 3, 2, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(32 * 4 * 10, 2),
        )

    def route(self, small, large):
        # A conservative threshold leaves uncertain plates in their native layout.
        use = (self(small).softmax(1)[:, 1] > 0.9).view(-1, 1, 1, 1)
        return tuple(torch.where(use, flatten_rows(x), x) for x in (small, large))


def fit_gate(data, device, seed):
    """Fit on real and synthetic training images. Reserve a tenth for diagnostics."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(data.double_rows, dtype=np.int64)
    real = np.arange(len(data)) < data.signature["plates"]
    ids = np.concatenate(
        [
            rng.permutation(np.flatnonzero((real == source) & (labels == y)))[:4096]
            for source in (True, False)
            for y in (0, 1)
        ]
    )
    rng.shuffle(ids)
    if len(np.unique(labels[ids])) != 2:
        raise ValueError("Both row layouts are required")
    with ThreadPoolExecutor(4) as pool:
        x = np.stack(list(pool.map(lambda i: data[i][0], ids)))[..., ::-1].copy()
    y = torch.from_numpy(labels[ids])
    train, check = np.arange(len(ids))[len(ids) // 10 :], np.arange(len(ids))[: len(ids) // 10]
    gate = RowGate().to(device)
    optimizer = torch.optim.AdamW(gate.parameters(), lr=0.002)
    for _ in range(6):
        rng.shuffle(train)
        for start in range(0, len(train), 128):
            idx = train[start : start + 128]
            images = tensor(x[idx], device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(gate(images), y[idx].to(device))
            loss.backward()
            optimizer.step()
    gate.eval().requires_grad_(False)
    with torch.no_grad():
        pred = torch.cat(
            [
                gate(tensor(x[check[i : i + 128]], device)).softmax(1)[:, 1].cpu() > 0.9
                for i in range(0, len(check), 128)
            ]
        )
    matrix = torch.bincount(y[check] * 2 + pred.long(), minlength=4).reshape(2, 2)
    return gate, dict(train=len(train), check=len(check), confusion=matrix.tolist(), threshold=0.9)
