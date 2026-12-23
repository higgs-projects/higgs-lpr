"""Fit the existing five-way head, with the complete character path frozen."""

import json
from copy import deepcopy
from itertools import batched

import numpy as np
import torch
import torch.nn.functional as F

from training import COLORS
from training.data.color import crops

from .images import inputs
from .layers import ctc
from .layers.color import class_weights


@torch.no_grad()
def features(model, root, split, sequence, size, *, excluded=()):
    device = next(model.parameters()).device
    batches = []
    size = size or (ctc.SIZE if sequence else (160, 64))
    for batch in batched(crops(root, split, size, excluded=excluded), 64):
        images, labels = zip(*batch)
        if sequence:
            x = torch.from_numpy(np.stack([ctc.normalize(im) for im in images])).contiguous().to(device)
        else:
            x = inputs([im[:, :, ::-1].copy() for im in images]).to(device)
        if hasattr(model, "color_features"):
            visual = model.color_features(x)
        elif sequence:
            visual = model.trunk(x)
        else:
            visual = model.color.features(x, model.trunk(x))
        batches.append((visual.cpu(), torch.tensor(labels)))
    return [torch.cat(part) for part in zip(*batches)]


@torch.no_grad()
def score(head, x, labels, epoch, batch=64):
    head.eval()
    size = len(COLORS)
    device = next(head.parameters()).device
    pred = torch.cat([head(chunk.to(device)).argmax(1).cpu() for chunk in x.split(batch)])
    matrix = torch.bincount(labels * size + pred, minlength=size**2).reshape(size, size)
    support = matrix.sum(1)
    recalls = matrix.diag() / support.clamp_min(1)
    return dict(
        epoch=epoch,
        correct=int(matrix.trace()),
        samples=len(labels),
        accuracy=int(matrix.trace()) / len(labels),
        macro_recall=float(recalls[support > 0].mean()),
        confusion=matrix.tolist(),
    )


def fit(head, training, validation, epochs, batch):
    device = next(head.parameters()).device
    x, labels = training
    freq = labels.bincount(minlength=len(COLORS)).float()
    weights = class_weights(labels).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0.005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00001)
    history = [score(head, *validation, 0, batch)]
    selected, best = 0, deepcopy(head.state_dict())
    for epoch in range(1, epochs + 1):
        head.train()
        for i in torch.randperm(len(labels)).split(batch):
            loss = F.cross_entropy(head(x[i].to(device)), labels[i].to(device), weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
        scheduler.step()
        row = score(head, *validation, epoch, batch)
        history.append(row)
        prior = history[selected]
        if (row["macro_recall"], row["correct"]) > (prior["macro_recall"], prior["correct"]):
            selected, best = epoch, deepcopy(head.state_dict())
    head.load_state_dict(best)
    return dict(
        device=device.type,
        colors=COLORS,
        training_counts=freq.int().tolist(),
        selected=selected,
        epochs=history,
    )


def fine_tune(model, root, folder, epochs, batch, *, sequence=False, size=None, excluded=()):
    """Refine only the colour head on the selected device, including the epoch-zero baseline."""
    model.eval().requires_grad_(False)
    training = features(model, root, "train", sequence, size, excluded=excluded)
    validation = features(model, root, "val", sequence, size)
    report = fit(model.color.requires_grad_(True), training, validation, epochs, batch)
    print("Colour validation", report["epochs"][report["selected"]], flush=True)
    (folder / "color.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report["selected"]
