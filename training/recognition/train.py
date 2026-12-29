"""Full training of CNN-CTC, SVTR and TransLPRNet using the same sample protocol."""

import json
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from math import ceil
from time import monotonic

import numpy as np
import torch

from training import COLORS
from training.data.manifest import samples
from training.evaluation.metrics import ProvinceMetrics
from training.sampling.augmentation import Augmenter, enabled
from training.sampling.sampler import epoch_order
from training.sampling.samples import training_samples

from . import INPUTS, WEIGHTS
from .cnn_ctc.net import CNNCTC
from .color import fine_tune
from .images import inputs
from .labels import decode, targets
from .layers import ctc
from .layers.color import class_weights, color_loss
from .layers.ctc import sequence_loss
from .svtr import checkpoint
from .svtr.guidance import SemanticGuidance
from .svtr.net import SVTR
from .translprnet.net import TransLPRNet, text_loss

MODELS = {"cnn_ctc": CNNCTC, "svtr": SVTR, "translprnet": TransLPRNet}


def batches(data, batch, device, pool, spec, *, indices=None, augment=None):
    if indices is None:
        indices = range(len(data))
    for group in batched(indices, batch):
        items = [data[i] for i in group]
        images = pool.map(lambda item: item.read(spec.size), items)
        if augment is not None:
            images = augment(np.stack(list(images)), group)
        if spec.ctc:
            pixels = torch.from_numpy(np.stack([ctc.normalize(im) for im in images])).contiguous()
        else:
            pixels = inputs([im[:, :, ::-1].copy() for im in images]).contiguous()
        labels = torch.tensor([item.color for item in items])
        yield pixels.to(device), [item.number for item in items], labels


@torch.inference_mode()
def validate(model, batches, spec, *, by_province=False):
    model.eval()
    provinces = ProvinceMetrics() if by_province else None
    plates = exact = labeled = correct = 0
    for images, numbers, labels in batches:
        logits, colors = model(images)
        if logits.shape != (len(numbers), spec.steps, len(spec.alphabet)):
            raise ValueError("Incompatible sequence output")
        if spec.ctc:
            predicted = [ctc.decode(ids) for ids in logits.argmax(-1).cpu().numpy()]
        else:
            predicted = decode(logits.cpu().numpy())
        matches = [text == expected for text, expected in zip(predicted, numbers, strict=True)]
        exact += sum(matches)
        if provinces:
            provinces.update(numbers, predicted, matches)
        plates += len(numbers)
        labeled += int((labels >= 0).sum())
        correct += int((colors.argmax(-1).cpu() == labels).sum())
    row = dict(plates=plates, exact=exact, color_labels=labeled, correct_color=correct)
    if provinces:
        row.update(provinces.report(row))
    return row


def fit(model, args, folder):
    key = args.recognizer
    spec = INPUTS[key]
    device, batch = args.recognition_device, args.recognition_batch
    training = list(training_samples(args, folder.parent))
    budget = args.recipe["sampling"]["samples_per_epoch"] if args.recipe else len(training)
    validation = list(samples(args.data, "val", scenes=args.scenes, rectification=args.rectification))
    if not training or not validation:
        raise ValueError("Training and validation both require labelled plates")

    labels = torch.tensor([item.color for item in training])
    weights = class_weights(labels).to(device)
    model.to(device).requires_grad_(True)
    guidance = SemanticGuidance().to(device) if args.svtr_guidance else None
    params = list(model.parameters())
    warmup = 0
    if guidance is not None:
        params.extend(guidance.parameters())
        warmup = min(1000, ceil(budget / batch))
    lr = 0.001 if args.ctc_scratch else 0.0001
    if key == "translprnet":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        lr = 0.0005 if key == "svtr" else lr
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.05 if key == "svtr" else 0.005)
    recovery = {}
    if getattr(args, "resume_from", None):
        recovery = json.loads((folder.parent / "run.json").read_bytes())["recovery"]
        for group in optimizer.param_groups:
            group["initial_lr"] = lr
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.recognition_epochs, eta_min=lr / 10, last_epoch=recovery.get("after_epoch", 0) - 1
    )
    report = dict(
        network=type(model).__name__,
        optimizer=type(optimizer).__name__,
        initial_lr=lr,
        seed=args.seed,
        batch=batch,
        device=str(device),
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        samples=len(training),
        color_counts={name: int((labels == i).sum()) for i, name in enumerate(COLORS)},
        epochs=[],
    )
    if guidance is not None:
        report["guidance"] = dict(
            train_only=sum(p.numel() for p in guidance.parameters()),
            warmup_steps=warmup,
            context=3,
            ctc_weight=0.1,
            guidance_weight=1.0,
        )
    print(key, "training", report, flush=True)
    resumable = key == "svtr" and bool(args.recipe)
    seen, total_loss, elapsed = 0, 0.0, 0.0
    rng_state = None
    if recovery:
        seen, total_loss, elapsed, rng_state = checkpoint.restore(
            folder, model, guidance, optimizer, scheduler, report, recovery
        )
        if not 0 <= seen <= budget or (seen != budget and seen % batch):
            raise ValueError("Invalid training cursor")
        checkpoint.save(
            folder, model, guidance, optimizer, scheduler, report, seen, total_loss, elapsed, rng_state
        )
    best = max(((r["exact"], r["correct_color"]) for r in report["epochs"]), default=(-1, -1))
    restart = report.get("restart", {})
    with ThreadPoolExecutor(max_workers=4) as pool:
        for epoch in range(len(report["epochs"]) + 1, args.recognition_epochs + 1):
            model.train()
            start = monotonic() - elapsed
            order = (
                epoch_order(folder.parent, epoch, len(training))
                if args.recipe
                else torch.randperm(len(training)).tolist()
            )
            augment = None
            if enabled(args.recipe):
                if seen and rng_state is None:
                    raise ValueError("Missing augmentation state for partial epoch")
                augment = Augmenter(args.recipe, args.seed, epoch, rng_state)
                rng_state = None
            for images, numbers, colors in batches(
                training, batch, device, pool, spec, indices=order[seen:], augment=augment
            ):
                # Leave colour BatchNorm statistics and optimizer state untouched without labels.
                model.color.train(bool((colors >= 0).any()))
                optimizer.zero_grad(set_to_none=True)
                if guidance is not None:
                    if epoch == 1 and seen < batch * warmup:
                        optimizer.param_groups[0]["lr"] = lr * (seen // batch + 1) / warmup
                    sequence = model.sequence(images)
                    logits, scores = model.readout(sequence)
                    # A legacy restart has no trained guidance head. Let it learn before
                    # its random gradients reach the recovered visual features.
                    if epoch - 1 == restart.get("after_epoch") and seen < batch * restart.get(
                        "guidance_detached_steps", 0
                    ):
                        sequence = sequence.detach()
                    ocr = 0.1 * sequence_loss(logits, numbers).to(device) + guidance.loss(sequence, numbers)
                elif spec.ctc:
                    logits, scores = model(images)
                    ocr = sequence_loss(logits, numbers).to(device)
                else:
                    labels_text = targets(numbers).to(device)
                    logits, scores = model(images, labels_text)
                    ocr = text_loss(logits, labels_text)
                loss = ocr + 0.2 * color_loss(scores, colors, weights)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 2.0, error_if_nonfinite=True)
                optimizer.step()
                seen += len(numbers)
                total_loss += loss.item() * len(numbers)
                if resumable and (seen == budget or seen % (batch * checkpoint.INTERVAL) == 0):
                    checkpoint.save(
                        folder,
                        model,
                        guidance,
                        optimizer,
                        scheduler,
                        report,
                        seen,
                        total_loss,
                        monotonic() - start,
                        augment.state() if augment else None,
                    )
                if seen == batch * 10 or seen % (batch * 100) == 0:
                    speed = seen / (monotonic() - start)
                    print(
                        key,
                        epoch,
                        seen,
                        "/",
                        budget,
                        f"loss={total_loss / seen:.5f}",
                        f"{speed:.1f} plates/s",
                        flush=True,
                    )
            scheduler.step()
            metrics = validate(
                model, batches(validation, batch, device, pool, spec), spec, by_province=bool(args.recipe)
            )
            row = dict(
                epoch=epoch,
                trained=seen,
                loss=total_loss / seen,
                seconds=round(monotonic() - start, 2),
                **metrics,
            )
            report["epochs"].append(row)
            print(key, {k: v for k, v in row.items() if k != "provinces"}, flush=True)
            score = metrics["exact"], metrics["correct_color"]
            if score > best:
                best = score
                report["selected"] = epoch
                model.save(folder / WEIGHTS[key].name)
            checkpoint.write_report(folder, report)
            seen, total_loss, elapsed = 0, 0.0, 0.0
            if resumable:
                checkpoint.save(
                    folder, model, guidance, optimizer, scheduler, report, seen, total_loss, elapsed
                )


def train(args, folder):
    name = args.recognizer
    cls = MODELS[name]
    spec = INPUTS[name]
    path = folder / WEIGHTS[name].name
    initial = args.recognition_weights
    model = cls.restore(initial) if initial else cls()
    if not args.color_only:
        fit(model, args, folder)
    if args.color:
        if not args.color_only:
            model = cls.restore(path)
        model.to(args.recognition_device)
        fine_tune(
            model,
            args.color,
            folder,
            args.color_epochs,
            args.recognition_batch,
            sequence=spec.ctc,
            size=spec.size,
            excluded=getattr(args, "_color_excluded", ()),
        )
        model.save(path)
