"""Progressive unfreezing from the same original checkpoint in each independent arm."""

import time

import numpy as np
import torch

from training import file_sha256
from training.artifacts import read, write_json
from training.recipes.sampling import epoch_order
from training.recognition import cpu_state
from training.recognition.images import inputs
from training.recognition.labels import targets, truth
from training.recognition.spatial_attention.net import SpatialAttention

from ..ablation import BEST, atomic_save, load, supervised_loss
from .metrics import measure

ARMS = ("attention", "last", "full")


def initial_model(args, previous):
    torch.manual_seed(args.seed)
    model = SpatialAttention.restore(args.recognition_weights)
    color = previous.with_name(previous.name + "-color")
    path = color / "recognition" / BEST
    if file_sha256(path) != read(color / "run.json")["checkpoints"]["recognition"]:
        raise ValueError("Shared color weights changed")
    state = load(path)
    for key, value in model.state_dict().items():
        if not key.startswith("color.") and not torch.equal(state[key], value):
            raise ValueError(f"Color checkpoint changed OCR tensor {key}")
    model.load_state_dict(state)
    return model.to(args.recognition_device).eval().requires_grad_(False)


def optimizer_for(model, arm, *, context_lr=1e-5):
    if arm not in ARMS:
        raise ValueError(arm)
    # Keep BN running statistics and dropout fixed even when computing gradients.
    model.eval().requires_grad_(False)
    head = model.spatial
    blocks = [(head.attn_conv1, 3e-5), (head.attn_conv2, 3e-5), (head.attn_proj, 3e-5)]
    if arm in ("last", "full"):
        blocks.append((model.trunk[6:], 1e-5))
    if arm == "full":
        blocks.append((model.trunk[:6], 3e-6))
        if context_lr:
            blocks.append((head.slot_context, context_lr))
        blocks.append((head.classifier, 1e-5))
    return torch.optim.AdamW(
        [{"params": block.requires_grad_(True).parameters(), "lr": lr} for block, lr in blocks],
        weight_decay=0.005,
    )


def logits(model, rgb):
    x = inputs(rgb).contiguous().to(next(model.parameters()).device)
    return model.spatial(model.spatial.extract(model.trunk(x)))


@torch.inference_mode()
def predict(model, images, rows, batch):
    result = []
    for start in range(0, len(rows), batch):
        scores = logits(model, images[rows[start : start + batch]])
        result.append(scores.argmax(-1).cpu().numpy())
    return truth(np.concatenate(result))


def train_epoch(model, optimizer, images, labels, train, order, epoch, batch):
    device = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    total = torch.zeros((), device=device)
    start = time.monotonic()
    for pos in range(0, len(order), batch):
        ids = order[pos : pos + batch]
        optimizer.zero_grad(set_to_none=True)
        loss = supervised_loss(logits(model, images[train[ids]]), labels[ids].to(device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0, error_if_nonfinite=True)
        optimizer.step()
        total += loss.detach() * len(ids)
        seen = pos + len(ids)
        if not pos or seen % 8192 == 0 or seen == len(order):
            mean = total.item() / seen
            speed = seen / (time.monotonic() - start)
            print(
                f"spatial_attention {epoch} {seen} / {len(order)} loss={mean:.6f} {speed:.1f} plates/s",
                flush=True,
            )
    return mean


def train_arm(args, root, folder, model, arm, index, quality, images, reference):
    train = np.flatnonzero(index["split"] == "train")
    rows = validation_rows(index)
    labels = targets(index["numbers"][train])
    optimizer = optimizer_for(model, arm)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.recognition_epochs)
    report = dict(
        arm=arm,
        epochs=[],
        selected=0,
        device=args.recognition_device,
        parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
    last = folder / "last.pt"
    manifest = file_sha256(root / "run.json")
    best = None
    if last.exists():
        state = load(last)
        if state["manifest"] != manifest or state["report"]["arm"] != arm:
            raise ValueError("Mismatched resume state")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        report, best = state["report"], state["best"]
        print("Restored epoch", len(report["epochs"]), flush=True)
    for epoch in range(len(report["epochs"]) + 1, args.recognition_epochs + 1):
        order = epoch_order(root, epoch, len(train))
        start = time.monotonic()
        mean = train_epoch(model, optimizer, images, labels, train, order, epoch, args.recognition_batch)
        scheduler.step()
        guesses = predict(model, images, rows, args.recognition_batch)
        row = measure(index, quality, rows, guesses, reference)
        row.update(epoch=epoch, loss=mean, trained=len(order), seconds=time.monotonic() - start)
        if best is None or row["score"] > report["epochs"][report["selected"] - 1]["score"]:
            report["selected"], best = epoch, {k: v.clone() for k, v in cpu_state(model).items()}
        report["epochs"].append(row)
        atomic_save(
            dict(
                manifest=manifest,
                model=cpu_state(model),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                report=report,
                best=best,
            ),
            last,
        )
        write_json(folder / "validation.json", report)
        print(
            "validation",
            epoch,
            row["exact"],
            "/",
            row["plates"],
            "dev",
            row["dev"]["exact"],
            "/",
            row["dev"]["plates"],
            "score",
            row["score"],
            flush=True,
        )
    atomic_save(best, folder / BEST)
    write_json(folder / "validation.json", report)


def validation_rows(index):
    return np.flatnonzero(np.isin(index["split"], ("dev", "val")))
