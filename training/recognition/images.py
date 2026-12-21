"""Normalize batches of RGB crops for the shared visual backbone."""

import numpy as np
import torch


def inputs(rgb_images):
    return torch.from_numpy(np.stack(rgb_images)).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)
