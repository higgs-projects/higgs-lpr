"""Store trainable vision recognizers with the ordered labels used for supervision."""

import torch
from torch import nn

from training import COLORS

from . import INPUTS, cpu_state


class VisionRecognitionModel(nn.Module):
    @classmethod
    def metadata(cls):
        name = cls.__name__.lower()
        return dict(network=name, alphabet=INPUTS[name].alphabet, colors=COLORS)

    def save(self, path):
        torch.save(dict(state_dict=cpu_state(self), **self.metadata()), path)

    @classmethod
    def restore(cls, path, device="cpu"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if any(checkpoint.get(k) != v for k, v in cls.metadata().items()):
            raise ValueError(f"Incompatible {cls.__name__} network or label order")
        model = cls()
        model.load_state_dict(checkpoint["state_dict"])
        return model.to(device).eval()
