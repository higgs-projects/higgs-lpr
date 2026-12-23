"""Train-only province supervision, online hard negatives and reproducible crop jitter."""

import time

import numpy as np
import torch
from torch.nn import functional as F

from training import PROVINCES, file_sha256
from training.artifacts import write_json
from training.recipes.ablation import resolve
from training.recipes.augmentation import jitter_crops
from training.recipes.sampling import epoch_order
from training.recognition import cpu_state
from training.recognition.images import inputs
from training.recognition.labels import targets
from training.recognition.layers.spatial import CosineClassifier

from ..ablation import BEST, atomic_save, load, supervised_loss
from ..vision.metrics import measure
from ..vision.train import optimizer_for, predict, validation_rows

# All four runs start from ClearLPR. The validation-selected unfreezing arm is the control.
CROP = resolve("crop_jitter")
if CROP.keys() != {"name", "files", "jitter"}:
    raise ValueError("Expected only a crop jitter policy")
ARMS = {
    "prefix": dict(aux=0.10, hard=0.0, recipe=None),
    "confusion": dict(aux=0.0, hard=0.05, recipe=None),
    "jitter": dict(aux=0.0, hard=0.0, recipe=CROP),
    "combined": dict(aux=0.10, hard=0.05, recipe=CROP),
}
N = len(PROVINCES)


def province_head(model):
    """Separate cosine classifier on the first visual slot before contextual mixing."""
    shared = model.spatial.classifier
    head = CosineClassifier(shared.weight.shape[1], N).to(shared.weight)
    with torch.no_grad():
        head.weight.copy_(shared.weight[1 : N + 1])
        head.scale.copy_(shared.scale)
    return head


def prefix_losses(logits, first, auxiliary=None, *, margin=1.0):
    # PROVINCES occupy ids 1..31. Keep a fixed batch shape for MPS, even for special plates.
    target = first - 1
    mask = ((target >= 0) & (target < N)).float()
    target = target.clamp(0, N - 1)
    denom = mask.sum().clamp_min(1)
    aux = logits.new_zeros(())
    if auxiliary is not None:
        aux = (F.cross_entropy(auxiliary, target, reduction="none") * mask).sum() / denom
    if margin is None:
        return aux, logits.new_zeros(())
    scores = logits[:, 0, 1 : N + 1]
    truth = scores.gather(1, target[:, None]).squeeze(1)
    ids = torch.arange(N, device=scores.device)
    rival = scores.masked_fill(ids[None, :] == target[:, None], -1e4).max(dim=1).values
    hard = (F.relu(margin + rival - truth) * mask).sum() / denom
    return aux, hard


def loss_terms(model, head, rgb, labels, cfg):
    x = inputs(rgb).contiguous().to(labels.device)
    slots = model.spatial.extract(model.trunk(x))
    logits = model.spatial(slots)
    main = supervised_loss(logits, labels)
    if not cfg["aux"] and not cfg["hard"]:
        return torch.stack([main, main.detach() * 0, main.detach() * 0])
    aux, hard = prefix_losses(
        logits,
        labels[:, 0],
        head(slots[:, 0]) if head is not None else None,
        margin=1.0 if cfg["hard"] else None,
    )
    return torch.stack([main, cfg["aux"] * aux, cfg["hard"] * hard])


def train_epoch(model, head, opt, images, labels, train, order, epoch, args, cfg):
    device = next(model.parameters()).device
    params = [p for group in opt.param_groups for p in group["params"]]
    total = torch.zeros(3, device=device)
    batch = args.recognition_batch
    rng = np.random.default_rng([args.seed, epoch])
    start = time.monotonic()
    for pos in range(0, len(order), batch):
        ids = order[pos : pos + batch]
        rgb = images[train[ids]]
        if cfg["recipe"]:
            rgb = jitter_crops(rgb, rng, **cfg["recipe"]["jitter"])
        opt.zero_grad(set_to_none=True)
        terms = loss_terms(model, head, rgb, labels[ids].to(device), cfg)
        terms.sum().backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0, error_if_nonfinite=True)
        opt.step()
        total += terms.detach() * len(ids)
        seen = pos + len(ids)
        if not pos or seen % 8192 == 0 or seen == len(order):
            mean = total.sum().item() / seen
            speed = seen / (time.monotonic() - start)
            print(
                f"spatial_attention {epoch} {seen} / {len(order)} loss={mean:.6f} {speed:.1f} plates/s",
                flush=True,
            )
    return dict(zip(("sequence", "prefix", "confusion"), (total / len(order)).tolist(), strict=True))


def train_arm(args, cache, folder, model, control, arm, index, quality, images, reference):
    cfg = ARMS[arm]
    optimizer = optimizer_for(model, control)
    head = province_head(model) if cfg["aux"] else None
    if head is not None:
        optimizer.add_param_group({"params": head.parameters(), "lr": 1e-4})
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.recognition_epochs)
    train = np.flatnonzero(index["split"] == "train")
    labels = targets(index["numbers"][train])
    rows = validation_rows(index)
    report = dict(
        arm=arm,
        control=control,
        epochs=[],
        selected=0,
        device=args.recognition_device,
        parameters=sum(p.numel() for g in optimizer.param_groups for p in g["params"]),
    )
    last = folder / "last.pt"
    manifest = file_sha256(folder.parent / "run.json")
    best = None
    if last.exists():
        saved = load(last)
        if saved["manifest"] != manifest or saved["report"]["arm"] != arm:
            raise ValueError("Different experiment checkpoint")
        model.load_state_dict(saved["model"])
        if head is not None:
            head.load_state_dict(saved["head"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        report, best = saved["report"], saved["best"]
        print("Restored epoch", len(report["epochs"]), flush=True)
    for epoch in range(len(report["epochs"]) + 1, args.recognition_epochs + 1):
        order = epoch_order(cache, epoch, len(train))
        start = time.monotonic()
        losses = train_epoch(model, head, optimizer, images, labels, train, order, epoch, args, cfg)
        scheduler.step()
        guesses = predict(model, images, rows, args.recognition_batch)
        row = measure(index, quality, rows, guesses, reference)
        row.update(
            epoch=epoch,
            loss=sum(losses.values()),
            losses=losses,
            trained=len(order),
            seconds=time.monotonic() - start,
        )
        if best is None or row["score"] > report["epochs"][report["selected"] - 1]["score"]:
            report["selected"], best = epoch, {k: v.clone() for k, v in cpu_state(model).items()}
        report["epochs"].append(row)
        atomic_save(
            dict(
                manifest=manifest,
                model=cpu_state(model),
                head=cpu_state(head) if head else None,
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
    # Auxiliary parameters are for supervision and resume only.
    atomic_save(best, folder / BEST)
    write_json(folder / "validation.json", report)
