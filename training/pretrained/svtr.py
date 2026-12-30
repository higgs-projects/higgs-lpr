"""Transfer PaddleOCR's Chinese SVTR-Tiny visual weights into the plate network."""

import pickle
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from training import PRETRAINED
from training.recognition.svtr.net import SVTR

from . import ensure


class Arrays(pickle.Unpickler):
    """The pinned pdparams file contains NumPy arrays and a string name mapping."""

    def find_class(self, module, name):
        if (module, name) not in {
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy", "ndarray"),
            ("numpy", "dtype"),
        }:
            raise pickle.UnpicklingError(f"Unexpected Paddle parameter type: {module}.{name}")
        return super().find_class(module, name)


def backbone():
    with tarfile.open(ensure("svtr"), "r:") as tar:
        member = tar.getmember("rec_svtr_tiny_none_ctc_ch_train/best_accuracy.pdparams")
        with tar.extractfile(member) as stream:
            arrays = Arrays(stream).load()
    return {
        k.removeprefix("backbone."): torch.from_numpy(v)
        for k, v in arrays.items()
        if k.startswith("backbone.")
    }


def transfer(source):
    state = {}
    # Fold upstream convolution bias into the running mean of the bias-free stem.
    for i in range(2):
        p = f"patch_embed.proj.{i}."
        dest = f"stem.{i}."
        state[dest + "0.weight"] = source[p + "conv.weight"]
        state[dest + "1.running_mean"] = source[p + "norm._mean"] - source[p + "conv.bias"]
        state[dest + "1.running_var"] = source[p + "norm._variance"]
        for tag in ("weight", "bias"):
            state[dest + "1." + tag] = source[p + "norm." + tag]
        # The stage transitions use BN + GELU locally, LayerNorm upstream.
        state[f"stages.{2 * i + 1}.0.weight"] = source[f"sub_sample{i + 1}.conv.weight"]

    grid = source["pos_embed"].transpose(1, 2).reshape(1, 64, 8, 80)
    state["position"] = F.interpolate(grid, (12, 42), mode="bicubic", align_corners=False)
    for i, depth in enumerate((3, 6, 3)):
        for j in range(depth):
            src = f"blocks{i + 1}.{j}."
            dst = f"stages.{2 * i}.layers.{j}."
            for tag in ("weight", "bias"):
                qkv = source[src + "mixer.qkv." + tag]
                if tag == "weight":
                    qkv = qkv.T
                width = (64, 128, 256)[i]
                q, kv = qkv.split([width, 2 * width])
                state[dst + "attention.query." + tag] = q
                state[dst + "attention.key_value." + tag] = kv
                for origin, target in (
                    ("norm1", "norm"),
                    ("norm2", "ff.0"),
                    ("mlp.fc1", "ff.1"),
                    ("mlp.fc2", "ff.3"),
                    ("mixer.proj", "attention.out"),
                ):
                    value = source[src + origin + "." + tag]
                    state[dst + target + "." + tag] = value.T if value.ndim == 2 else value
    for tag in ("weight", "bias"):
        state["text.0." + tag] = source["norm." + tag]
    state["text.1.weight"] = source["last_conv.weight"][:, :, 0, 0]
    state["text.1.bias"] = torch.zeros(192)

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(3912)
        model = SVTR().eval()
    # Leave just the new BN layers and the two task classifiers at their initial values.
    initial = model.state_dict()
    for key, value in initial.items():
        if key.endswith("num_batches_tracked") or key.startswith(
            ("stages.1.1.", "stages.3.1.", "text.4.", "color.")
        ):
            state[key] = value
    model.load_state_dict(state, strict=True)
    return model


def matches_transfer(expected, existing):
    """Only the bicubic position grid can round differently across CPU architectures."""
    return expected.keys() == existing.keys() and all(
        torch.allclose(tensor, existing[key], atol=1e-6, rtol=0)
        if key == "position"
        else torch.equal(tensor, existing[key])
        for key, tensor in expected.items()
    )


def main():
    model = transfer(backbone())
    dest = PRETRAINED / "transfer" / "recog_svtr.pt"
    dest.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        candidate = Path(tmp) / dest.name
        model.save(candidate)
        check = SVTR.restore(candidate)
        with torch.inference_mode():
            text, colors = check(torch.zeros(1, 3, 48, 168))
        if (
            text.shape != (1, 42, 86)
            or colors.shape != (1, 5)
            or not all(x.isfinite().all() for x in (text, colors))
        ):
            raise ValueError("Invalid SVTR-T output")
        if dest.exists():
            previous = SVTR.restore(dest).state_dict()
            if not matches_transfer(check.state_dict(), previous):
                raise FileExistsError(f"Different checkpoint already exists: {dest}")
        else:
            dest.hardlink_to(candidate)
    print(f"SVTR-T: {dest} (CTC and colour classifiers need training)")


if __name__ == "__main__":
    main()
