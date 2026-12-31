"""Normalize recognition batches for training and paired evaluation."""

import numpy as np
import torch


def inputs(rgb_images):
    return torch.from_numpy(np.stack(rgb_images)).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)


def model_inputs(images, spec, device):
    """Start with BGR crops at the model resolution, then follow its input contract."""
    x = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous().to(device).float()
    if spec.ctc:
        return (x / 255 - 0.588) / 0.193
    return x.flip(1) / 127.5 - 1
