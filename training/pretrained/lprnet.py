"""Isolated inference reference for sirius-ai/LPRNet_Pytorch. No project CTC remapping."""

import argparse
from pathlib import Path

import cv2
import torch
from torch import nn
from torch.nn import functional as F

from . import ensure

# Upstream puts the CTC blank last and the letters I/O after Z.
SYMBOLS = (
    "京沪津渝冀晋蒙辽吉黑苏浙皖闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新0123456789ABCDEFGHJKLMNPQRSTUVWXYZIO-"
)


def block(source, width):
    inner = width // 4
    return nn.Sequential(
        nn.Conv2d(source, inner, 1),
        nn.ReLU(),
        nn.Conv2d(inner, inner, (3, 1), padding=(1, 0)),
        nn.ReLU(),
        nn.Conv2d(inner, inner, (1, 3), padding=(0, 1)),
        nn.ReLU(),
        nn.Conv2d(inner, width, 1),
    )


class LPRNet(nn.Module):
    """94 x 24 BGR input, 18 CTC steps, no colour head."""

    def __init__(self):
        super().__init__()
        n = len(SYMBOLS)
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(3, 1),
            block(64, 128),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(3, (1, 2)),
            block(64, 256),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            block(256, 256),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(3, (1, 2)),
            nn.Dropout(),
            nn.Conv2d(64, 256, (1, 4)),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Dropout(),
            nn.Conv2d(256, n, (13, 1)),
            nn.BatchNorm2d(n),
            nn.ReLU(),
        )
        self.container = nn.Conv2d(448 + n, n, 1)

    @classmethod
    def restore(cls):
        weights = torch.load(ensure("lprnet"), map_location="cpu", weights_only=True)
        state = {
            k.replace(".block.", ".").replace("container.0.", "container."): v for k, v in weights.items()
        }
        model = cls()
        model.load_state_dict(state, strict=True)
        return model.eval()

    def forward(self, image):
        # The original 3D max-pool uses a channel kernel of one with strides 2 and 4.
        first = self.backbone[:3](image)
        second = self.backbone[3:7](first)
        third = self.backbone[7:14](second[:, ::2])
        last = self.backbone[14:](third[:, ::4])
        scales = [F.avg_pool2d(first, 5), F.avg_pool2d(second, 5), F.avg_pool2d(third, (4, 10), (4, 2)), last]
        merged = torch.cat([x / x.square().mean().clamp_min(1e-12) for x in scales], dim=1)
        return self.container(merged).mean(2).transpose(1, 2)

    @torch.inference_mode()
    def read(self, bgr):
        image = torch.from_numpy(cv2.resize(bgr, (94, 24))).permute(2, 0, 1).float()
        logits = self((image[None] - 127.5) / 128.0)
        ids = logits[0].argmax(-1).unique_consecutive().tolist()
        return "".join(SYMBOLS[i] for i in ids if i != len(SYMBOLS) - 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crop", type=Path, help="one rectified plate crop")
    args = parser.parse_args()
    image = cv2.imread(str(args.crop))
    if image is None:
        parser.error("Unreadable plate crop")
    print(LPRNet.restore().read(image))
