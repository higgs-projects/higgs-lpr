"""Full-network training of CNN+CTC, ClearLPR and SVTR-T."""

import json
from concurrent.futures import ThreadPoolExecutor
from math import ceil
from time import monotonic

import torch

from training import COLORS
from training.data.manifest import samples
from training.evaluation.metrics import ProvinceMetrics
from training.sampling.sampler import epoch_order
from training.sampling.samples import training_samples

from . import CHECKPOINT_FILES, INPUTS, checkpoint
from .augmentation import Augmenter, enabled
from .color import fine_tune
from .images import model_inputs
from .labels import decode, targets
from .layers import ctc
from .layers.color import class_weights, color_loss
from .layers.ctc import sequence_loss
from .loading import CropReader, training_readers
from .networks import RECOGNITION_MODELS
from .svtr.guidance import SemanticGuidance


def batches(data, batch, device, pool, spec, *, indices=None, augment=None, reader=None, prefetch=False):
    if indices is None:
        indices = range(len(data))
    source = reader if reader is not None else CropReader(data, spec.size)
    for images, numbers, ids in source.batches(indices, batch, pool, prefetch=prefetch):
        labels = torch.tensor([data[i].color for i in ids])
        if augment is not None:
            images = augment(images, ids, labels)
        yield model_inputs(images, spec, device), numbers, labels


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
    rates = {"svtr": 0.0005, "cnn_ctc": 0.001 if args.ctc_scratch else 0.0001, "clearlpr": 0.00003}
    lr = args.learning_rate or rates[key]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.05 if key == "svtr" else 0.005)
    recovery = {}
    if getattr(args, "_restart", False) and (folder / "last.pt").exists():
        recovery = dict(parent=folder.parent.name, mode="full", files={})
    elif getattr(args, "resume_from", None):
        recovery = json.loads((folder.parent / "run.json").read_bytes())["recovery"]
        for group in optimizer.param_groups:
            group["initial_lr"] = lr
    constant = getattr(args, "svtr_constant_lr", False)
    # Equal endpoints keep the rate fixed and preserve the checkpoint's epoch cursor.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        args.recognition_epochs,
        eta_min=lr if constant else lr / 10,
        last_epoch=recovery.get("after_epoch", 0) - 1,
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
    if key != "svtr":
        report.update(recognizer=key, prefer_earlier=args.prefer_earlier)
    if constant:
        report.update(lr_schedule="constant", warmup_steps=0)
    if guidance is not None:
        report["guidance"] = dict(
            train_only=sum(p.numel() for p in guidance.parameters()),
            warmup_steps=warmup,
            context=3,
            ctc_weight=0.1,
            guidance_weight=1.0,
        )
    print(key, "training", report, flush=True)
    resumable = bool(args.recipe)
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

    def selection(row):
        return row["exact"], 0 if args.prefer_earlier else row["correct_color"]

    best = max(map(selection, report["epochs"]), default=(-1, -1))
    restart = report.get("restart", {})
    train_reader, val_reader, prefetch = training_readers(device, spec.size, training, validation)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for epoch in range(len(report["epochs"]) + 1, args.recognition_epochs + 1):
            model.train()
            start = monotonic() - elapsed
            rate = optimizer.param_groups[0]["lr"]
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
                training,
                batch,
                device,
                pool,
                spec,
                indices=order[seen:],
                augment=augment,
                reader=train_reader,
                prefetch=prefetch,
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
                else:
                    logits, scores = model(images)
                    if spec.ctc:
                        ocr = sequence_loss(logits, numbers).to(device)
                    else:
                        ocr = torch.nn.functional.cross_entropy(
                            logits.flatten(0, 1), targets(numbers).flatten().to(device)
                        )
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
                if seen in (batch, batch * 10, budget) or seen % (batch * 100) == 0:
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
                model,
                batches(validation, batch, device, pool, spec, reader=val_reader, prefetch=prefetch),
                spec,
                by_province=bool(args.recipe),
            )
            row = dict(
                epoch=epoch,
                trained=seen,
                lr=rate,
                loss=total_loss / seen,
                seconds=round(monotonic() - start, 2),
                **metrics,
            )
            report["epochs"].append(row)
            print(key, {k: v for k, v in row.items() if k != "provinces"}, flush=True)
            score = selection(metrics)
            if score > best:
                best = score
                report["selected"] = epoch
                model.save(folder / CHECKPOINT_FILES[key])
            checkpoint.write_report(folder, report)
            seen, total_loss, elapsed = 0, 0.0, 0.0
            if resumable:
                checkpoint.save(
                    folder, model, guidance, optimizer, scheduler, report, seen, total_loss, elapsed
                )


def train(args, folder):
    name = args.recognizer
    cls = RECOGNITION_MODELS[name]
    spec = INPUTS[name]
    path = folder / CHECKPOINT_FILES[name]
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
