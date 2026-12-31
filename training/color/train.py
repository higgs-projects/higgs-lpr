"""Fit the existing five-way head, with the complete character path frozen."""

import json
from copy import deepcopy
from itertools import batched

import numpy as np
import torch
import torch.nn.functional as F

from training import COLORS
from training.data.color import crops
from training.recognition import CHECKPOINT_FILES, INPUTS
from training.recognition.images import model_inputs
from training.recognition.networks import RECOGNITION_MODELS


def class_weights(labels):
    counts = labels.bincount(minlength=len(COLORS)).float()
    return (counts.max().clamp_min(1) / counts.clamp_min(1)).pow(0.42)


@torch.no_grad()
def features(model, root, split, spec, *, excluded=(), flips=False):
    device = next(model.parameters()).device
    batches = []
    model.eval()
    for batch in batched(crops(root, split, spec.size, excluded=excluded), 64):
        images, labels = zip(*batch)
        x = model_inputs(np.stack(images), spec, device)
        visual = model.color_features(x)
        if flips:
            # A frozen CNN is not flip-equivariant. Flip inputs before extraction.
            visual = torch.stack((visual, model.color_features(x.flip(-1))), dim=1)
        batches.append((visual.cpu(), torch.tensor(labels)))
    if not batches:
        raise ValueError(f"No labelled colour crops in {split}")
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


def color_optimizer(head, epochs, upstream):
    if upstream:
        optimizer = torch.optim.SGD(head.parameters(), lr=0.0025, momentum=0.9, weight_decay=5e-4)
        return optimizer, torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0.005)
    return optimizer, torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00001)


def fit(head, training, validation, epochs, batch, *, upstream=False):
    device = next(head.parameters()).device
    x, labels = training
    freq = labels.bincount(minlength=len(COLORS)).float()
    weights = None if upstream else class_weights(labels).to(device)
    optimizer, scheduler = color_optimizer(head, epochs, upstream)
    history = [score(head, *validation, 0, batch)]
    selected, best = 0, deepcopy(head.state_dict())
    for epoch in range(1, epochs + 1):
        head.train()
        for i in torch.randperm(len(labels)).split(batch):
            visual = x[i, torch.randint(2, (len(i),))] if upstream else x[i]
            loss = F.cross_entropy(
                head(visual.to(device)), labels[i].to(device),
                weight=weights, label_smoothing=0.1 if upstream else 0.0,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not upstream:
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
        scheduler.step()
        row = score(head, *validation, epoch, batch)
        history.append(row)
        print("color", epoch, "accuracy", row["accuracy"], "macro_recall", row["macro_recall"], flush=True)
        prior = history[selected]
        if upstream:
            improved = row["correct"] > prior["correct"]
        else:
            improved = (row["macro_recall"], row["correct"]) > (prior["macro_recall"], prior["correct"])
        if improved:
            selected, best = epoch, deepcopy(head.state_dict())
    head.load_state_dict(best)
    return dict(
        device=device.type,
        optimizer=type(optimizer).__name__,
        label_smoothing=0.1 if upstream else 0.0,
        colors=COLORS,
        training_counts=freq.int().tolist(),
        selected=selected,
        epochs=history,
    )


def ocr_state(model):
    """Include running statistics as well as parameters. Never snapshot the mutable colour head."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if not k.startswith("color.")}


def train(args, folder):
    """Reload the best OCR epoch, update only its colour head and verify the merged checkpoint."""
    key = args.recognizer
    path = folder / CHECKPOINT_FILES[key]
    source = args.recognition_weights if args.color_only else path
    cls = RECOGNITION_MODELS[key]
    model = cls.restore(source, args.recognition_device).eval().requires_grad_(False)
    frozen = ocr_state(model)
    if not args.color_only:
        model.save(folder / "ocr.pt")
    upstream = args.ctc_upstream
    spec = INPUTS[key]
    training = features(
        model, args.color, "train", spec, excluded=getattr(args, "_color_excluded", ()), flips=upstream
    )
    validation = features(model, args.color, "val", spec)
    report = fit(
        model.color.requires_grad_(True), training, validation, args.color_epochs, args.recognition_batch,
        upstream=upstream,
    )
    candidate = path.with_suffix(".tmp")
    model.eval().save(candidate)
    try:
        merged = ocr_state(cls.restore(candidate))
        if merged.keys() != frozen.keys() or any(not torch.equal(frozen[k], merged[k]) for k in frozen):
            raise ValueError("Frozen OCR parameters or running statistics changed during colour training")
        candidate.replace(path)
    finally:
        candidate.unlink(missing_ok=True)
    report.update(recognizer=key, ocr_unchanged=True)
    print("Colour validation", report["epochs"][report["selected"]], flush=True)
    (folder / "color.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
