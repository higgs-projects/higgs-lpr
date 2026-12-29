"""Verify the actual model, gradient path, checkpoint and ONNX without publishing weights."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from experiments.ocr.paired import setup, train_epochs
from training import OUTPUT, file_sha256
from training.artifacts import read, verify, write_json
from training.recipes.ablation import paired_recipes
from training.recognition import cpu_state
from training.recognition.export import export
from training.recognition.spatial_attention.net import SpatialAttention

from . import ARMS, CONFIG, ROOT, arguments, optimizer

PREVIOUS = OUTPUT / "baselines/spatial-02"


def check(arm, args, tmp):
    device = args.recognition_device
    args.study_optimizer = optimizer(arm)
    model, opt, _ = setup(args, PREVIOUS)
    ctx = model.spatial.slot_context
    assert not any(m.training for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d))
    assert all(p.requires_grad == (arm != "frozen") for p in ctx.parameters())
    before = {k: v.clone() for k, v in ctx.state_dict().items()}
    if arm == "isolated":
        slots = torch.randn(32, 8, 128, device=device, requires_grad=True)
        grad = torch.autograd.grad(ctx(slots)[:, 0].sum(), slots)[0]
        assert grad[:, 0].abs().sum() > 0 and grad[:, 1:].abs().sum() == 0
    x = torch.randn(32, 3, 64, 160, device=device)
    scores = model(x)[0]
    scores.square().mean().backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
    opt.step()
    assert any(not torch.equal(v, before[k]) for k, v in ctx.state_dict().items()) == (arm != "frozen")
    if arm == "gated":
        assert ctx.prefix_gate.weight.grad.abs().sum() > 0
    checkpoint = tmp / "smoke.pt"
    torch.save(cpu_state(model), checkpoint)
    restored = SpatialAttention.restore(checkpoint, device)
    with torch.no_grad():
        torch.testing.assert_close(restored(x)[0], model(x)[0])
    export(checkpoint, tmp, recognizer="spatial_attention")
    print(device, "+ ONNX OK", arm, [g["lr"] for g in opt.param_groups], flush=True)


def sample_check(arm, args, tmp):
    """Use two short epochs of the sealed training pool and a separate validation slice."""
    pool = ROOT / "pool"
    seal = read(pool / "seal.json")
    assert seal["config"] == CONFIG
    for name, digest in seal["hashes"].items():
        verify(pool / name, digest)
    sampling = read(pool / "run.json")["sampling"]
    n = sampling["real"]
    data = tuple(
        np.load(pool / f"{key}.npy", mmap_mode="r" if key == "rgb" else None)[: n + 128]
        for key in ("rgb", "numbers", "colors")
    )
    assert all(len(a) == n + 128 for a in data)
    (tmp / "recognition").mkdir()
    write_json(tmp / "run.json", dict(arm=arm, smoke=True))
    args.order_folder = tmp
    args.recognition_epochs = 2
    orders = []
    for item in sampling["epochs"][:2]:
        path = pool / "sampling" / f"{item['epoch']}.npy"
        verify(path, item["sha256"])
        order = np.load(path)[:1024]
        np.save(tmp / path.name, order)
        orders.append(dict(epoch=item["epoch"], draws=len(order), sha256=file_sha256(tmp / path.name)))
    recipe = paired_recipes(args.recipe, {"D": CONFIG["augmentation"]})["D"]

    def train():
        return train_epochs(args, tmp, tmp, PREVIOUS, arm, data, orders, n, deformation=recipe["deformation"])

    best = cpu_state(train())
    restored = cpu_state(train())
    assert all(torch.equal(value, restored[name]) for name, value in best.items())
    report = read(tmp / "recognition/validation.json")
    assert len(report["epochs"]) == 2 and all(e["plates"] == 128 for e in report["epochs"])
    print(arm, "sample training and checkpoint reload OK", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "mps"), default="mps")
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    parser.add_argument("--samples", action="store_true")
    opts = parser.parse_args()
    if opts.device == "cuda":
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Select exactly one GPU with CUDA_VISIBLE_DEVICES")
        print(
            "GPU", os.getenv("HIGGS_GPU"), torch.cuda.get_device_name(), torch.__version__, torch.version.cuda
        )
    for arm in opts.arms:
        args = arguments(opts.device)
        with TemporaryDirectory() as folder:
            check(arm, args, Path(folder))
            if opts.samples:
                sample_check(arm, args, Path(folder))
