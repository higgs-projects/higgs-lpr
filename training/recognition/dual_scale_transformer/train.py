"""Train the dual-scale plate Transformer on characters and annotated colours."""

import argparse
import json
import math
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from training import COLORS, OUTPUT, ROOT, file_sha256
from training.cli import positive_int
from training.data.color import prepare as prepare_colors
from training.data.paths import settings

from .. import DUAL_SCALE_CHECKPOINT, SPATIAL_ATTENTION_WEIGHTS, cpu_state
from ..color import fine_tune
from ..layers.color import class_weights, color_loss
from .correction import CONFIDENCE, CharacterCorrector, type_prior
from .data import training_sets
from .evaluate import evaluate, load_run
from .focus import Focus, rivals
from .layout import Layout
from .net import DEPTH, HEADS, WIDTH, DualScaleTransformer
from .restoration import Restorer
from .rows import fit_gate
from .sampling import MIXES, RECIPES, sampling
from .supervision import AuxiliaryHeads


def groups(model):
    layers = [
        (model.trunk[:4], 0.000008),
        (model.trunk[4:], 0.000022),
        (model.spatial, 0.000050),
        (model.decoder, 0.00011),
    ]
    if model.color is not None:
        layers.append((model.color, 0.00011))
    if model.supervision is not None:
        layers.append((model.supervision, 0.0008))
    if model.restorer is not None:
        layers.append((model.restorer, 0.0004))
    if model.corrector is not None:
        layers.append((model.corrector, 0.0006))
    return layers


def snapshots(model):
    return [torch.cat([p.detach().cpu().flatten() for p in m.parameters()]) for m in model.trunk]


@torch.inference_mode()
def mine(model, train, batch, device):
    model.eval()
    other = np.empty_like(train.labels)
    margins = np.empty(train.labels.shape, dtype=np.float32)
    for ids, small, large in train.batches(batch, device):
        main = model(small, large).characters
        other[ids], margins[ids] = rivals(main.cpu().numpy(), train.labels[ids])
    return Focus(train.labels, other, margins)


def save_checkpoint(model, dest):
    path = dest / DUAL_SCALE_CHECKPOINT
    tmp = path.with_suffix(".tmp")
    torch.save(cpu_state(model), tmp)
    tmp.replace(path)
    return file_sha256(path)


def train(
    folder,
    dest,
    device,
    epochs,
    batch,
    seed,
    parent=None,
    *,
    color_weight=None,
    color=None,
    color_epochs=15,
    recipe=None,
    inputs=None,
    draws=262144,
    root=None,
):
    if dest.exists():
        raise FileExistsError(dest)
    if color_weight is not None and (not math.isfinite(color_weight) or color_weight < 0):
        raise ValueError("Colour weight must be non-negative and finite")
    if recipe and (not parent or not inputs or not root or epochs != 1 or color):
        raise ValueError(
            "Controlled runs require a parent, sampling inputs and one pass without colour refitting"
        )
    if inputs and not recipe:
        raise ValueError("Specify a recipe to use sampling inputs")
    cv2.setNumThreads(1)
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    rng = np.random.default_rng(seed)
    data, val = training_sets(folder)
    signatures = dict(train=data.signature, val=val.signature)
    focus = None
    if parent:
        model, origin = load_run(parent, device, signatures)
        if color_weight is None:
            color_weight = origin.get("color_weight", 0.0)
        if (color_weight > 0) != (model.color is not None):
            raise ValueError("Use the same colour head setting as the parent run")
        init = dict(parent=origin["checkpoint"])
    else:
        color_weight = 0.2 if color_weight is None else color_weight
        model = DualScaleTransformer(initial=SPATIAL_ATTENTION_WEIGHTS, with_color=color_weight > 0).to(
            device
        )
        init = dict(initial=file_sha256(SPATIAL_ATTENTION_WEIGHTS))
    if color is not None:
        if model.color is None:
            raise ValueError("Extra colour crops require a model with a colour head")
        init.update(color_data=prepare_colors(color, folder), color_epochs=color_epochs)
    order = None
    difficult = recipe in ("hard", "synthetic", "rows", "joint", *MIXES)
    if recipe:
        if any(m is not None for m in (model.row_gate, model.supervision, model.restorer, model.corrector)):
            raise ValueError("Start matched ablations from a plain DualScaleTransformer checkpoint")
        order, init["sampling"] = sampling(
            data, root, inputs, init["parent"], signatures, recipe, draws, seed
        )
        if recipe in ("rows", "joint"):
            model.row_gate, init["row_gate"] = fit_gate(data, device, seed)
        if recipe == "joint":
            model.supervision = AuxiliaryHeads().to(device)
        if recipe in MIXES:
            model.corrector = CharacterCorrector().to(device)
            model.corrector.prior.copy_(type_prior(data.labels))
            if recipe == "restore":
                model.restorer = Restorer().to(device)
        torch.manual_seed(seed)
    elif parent:
        focus = mine(model, data, batch, device)
        init["focus"] = focus.summary
    labels = torch.from_numpy(data.colors)
    camera = recipe == "camera" or model.restorer is not None
    if model.corrector is not None:
        init.update(correction_threshold=CONFIDENCE, camera=camera)
    if model.restorer is not None:
        init["restoration_weight"] = 0.5
    if model.supervision is not None:
        init["auxiliary_weights"] = dict(ctc=0.10, province=0.15)
    weights = class_weights(labels).to(device)
    dest.mkdir(parents=True)
    Layout.fit(data.labels).save(dest / "layout.json")
    initial = snapshots(model)
    cfg = groups(model)
    if parent:
        cfg = [(m, rate * 0.8) for m, rate in cfg]
    rates = [lr for _, lr in cfg]
    optimizer = torch.optim.AdamW([dict(params=m.parameters(), lr=lr) for m, lr in cfg], weight_decay=0.015)
    ocr_params = [p for name, p in model.named_parameters() if not name.startswith("corrector.")]
    steps = math.ceil((len(data) if order is None else len(order)) / batch)
    total_steps = epochs * steps
    schedule = None
    if total_steps > 2:
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            rates,
            total_steps=total_steps,
            pct_start=0.1 if total_steps > 10 else 0.5,
            cycle_momentum=False,
            div_factor=10,
            final_div_factor=10,
        )
    meta = dict(
        run=dest.parent.name,
        network=type(model).__name__,
        colors=COLORS if model.color is not None else [],
        color_weight=color_weight,
        color_counts={name: int((data.colors == i).sum()) for i, name in enumerate(COLORS)},
        color_missing=int((data.colors < 0).sum()),
        device=device,
        seed=seed,
        epochs=epochs,
        batch=batch,
        steps=steps,
        samples=len(data),
        data=signatures,
        width=WIDTH,
        depth=DEPTH,
        heads=HEADS,
        rates=rates,
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        lock=file_sha256(ROOT.parent / "uv.lock"),
        history=[],
        **init,
    )
    print(meta, flush=True)
    best = (-1, -1)
    start = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        seen = np.zeros(len(data), dtype=np.int32)
        losses = []
        batches = data.batches(batch, device, rng, order=order, difficult=difficult, camera=camera)
        for step, (ids, small, large, *clean) in enumerate(batches, 1):
            np.add.at(seen, ids, 1)
            chars = torch.from_numpy(data.labels[ids])
            y = chars.to(device).flatten()
            optimizer.zero_grad(set_to_none=True)
            if model.corrector is not None:
                (refined, aux, colors), main, restored = model(small, large, details=True)
            elif model.supervision is None:
                main, aux, colors = model(small, large)
            else:
                (main, aux, colors), (ctc, province) = model(small, large, targets=chars)
            if focus is not None:
                loss = focus.loss(main, aux, y, ids)
            else:
                loss = F.cross_entropy(main.flatten(0, 1), y) + 0.35 * F.cross_entropy(aux.flatten(0, 1), y)
            if model.supervision is not None:
                weights_aux = init["auxiliary_weights"]
                loss = loss + weights_aux["ctc"] * ctc + weights_aux["province"] * province
            if model.restorer is not None:
                loss = loss + init["restoration_weight"] * model.restorer.loss(restored, clean[0])
            if model.corrector is not None:
                loss = loss + model.corrector.loss(refined, main, y)
            if colors is not None:
                # Check for missing labels on the CPU before transferring the targets.
                loss = loss + color_weight * color_loss(colors, labels[ids], weights)
            loss.backward()
            if step == 1:
                for name, param in model.named_parameters():
                    if (
                        param.requires_grad
                        and param.grad is None
                        and not (name.startswith("color.") and (data.colors[ids] < 0).all())
                    ):
                        raise RuntimeError(f"{name} is disconnected from the loss")
            torch.nn.utils.clip_grad_norm_(ocr_params, 2.0, error_if_nonfinite=True)
            if model.corrector is not None:
                torch.nn.utils.clip_grad_norm_(model.corrector.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
            if schedule:
                schedule.step()
            losses.append(loss.item())
            if step == 1 or step % 50 == 0:
                print(epoch, step, round(float(np.mean(losses)), 5), flush=True)
        expected = np.ones_like(seen) if order is None else np.bincount(order, minlength=len(data))
        if not (seen > 0).all() or not np.array_equal(seen, expected):
            raise RuntimeError("Did not cover the planned training plates")
        metrics = evaluate(model, val, batch, device)
        deltas = [float((b - a).norm() / a.norm()) for a, b in zip(initial, snapshots(model), strict=True)]
        if not all(math.isfinite(d) and d > 0 for d in deltas):
            raise RuntimeError("Check visual backbone updates")
        row = dict(
            epoch=epoch,
            unique_plates=len(data),
            draws=int(seen.sum()),
            val=metrics,
            trunk_relative_change=deltas,
            loss=float(np.mean(losses)),
            seconds=round(time.monotonic() - start, 1),
        )
        meta["history"].append(row)
        score = metrics["correct"], metrics.get("color_correct", 0)
        if score > best:
            best = score
            meta.update(selected=epoch, checkpoint=save_checkpoint(model, dest))
        (dest / "fit.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
        print(row, flush=True)
    if color is not None:
        selected, _ = load_run(dest, device, signatures)
        meta["color_selected"] = fine_tune(selected, color, dest, color_epochs, batch)
        meta["final_val"] = evaluate(selected, val, batch, device)
        meta["checkpoint"] = save_checkpoint(selected, dest)
        (dest / "fit.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument(
        "--parent", type=Path, help="mine training confusions using an earlier run on these splits"
    )
    p.add_argument("--root", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    p.add_argument("--epochs", type=positive_int, default=4)
    p.add_argument("--seed", type=int, default=842)
    p.add_argument("--batch", type=positive_int, default=32)
    p.add_argument("--recipe", choices=RECIPES, help="controlled continuation from --parent with --epochs 1")
    p.add_argument(
        "--inputs", type=Path, help="sampling inputs from training.recognition.dual_scale_transformer.prepare"
    )
    p.add_argument("--draws", type=positive_int, default=262144, help="training examples per controlled run")
    p.add_argument(
        "--color-weight",
        type=float,
        help="colour loss weight (default 0.2, 0 for OCR only, inherited for --parent)",
    )
    p.add_argument(
        "--color", type=Path, nargs="?", const=True, help="fine-tune the colour head on extra crops"
    )
    p.add_argument("--color-epochs", type=positive_int, default=15)
    args = p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run):
        p.error("Use a simple run name")
    paths = settings(args.config, root=args.root)
    tasks = paths.tasks
    if args.color is True:
        if "color" not in tasks:
            p.error("Configure tasks.color or specify --color PATH")
        args.color = tasks["color"]
    if args.color and args.color_weight == 0:
        p.error("--color requires a positive --color-weight")
    run = OUTPUT / args.run
    if run.exists():
        p.error(f"Run already exists: {run}")
    train(
        tasks["detector"],
        run / "recognition",
        args.device,
        args.epochs,
        args.batch,
        args.seed,
        args.parent,
        color_weight=args.color_weight,
        color=args.color,
        color_epochs=args.color_epochs,
        recipe=args.recipe,
        inputs=args.inputs,
        draws=args.draws,
        root=paths.root,
    )
