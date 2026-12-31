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
from .clearlpr.auxiliary import AuxiliaryCTC
from .images import model_inputs
from .labels import decode, targets
from .layers import ctc
from .layers.ctc import sequence_loss
from .loading import CropReader, training_readers
from .networks import RECOGNITION_MODELS
from .svtr.guidance import SemanticGuidance
from .svtr.optimizer import transfer_optimizer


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
    plates = exact = 0
    for images, numbers, _ in batches:
        logits = model.forward_text(images)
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
    row = dict(plates=plates, exact=exact)
    if provinces:
        row.update(provinces.report(row))
    return row


def upstream_ocr(model, lr):
    """Keep the colour branch and its running statistics out of the character stage."""
    model.color.eval().requires_grad_(False)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=lr)
    return optimizer, torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[60, 80], gamma=0.1)


def fit(model, args, folder):
    key = args.recognizer
    spec = INPUTS[key]
    device, batch = args.recognition_device, args.recognition_batch
    training = list(training_samples(args, folder.parent))
    upstream = getattr(args, "ctc_upstream", False)
    budget = len(training) if upstream or not args.recipe else args.recipe["sampling"]["samples_per_epoch"]
    validation = list(samples(args.data, "val", scenes=args.scenes, rectification=args.rectification))
    if not training or not validation:
        raise ValueError("Training and validation both require labelled plates")

    labels = torch.tensor([item.color for item in training])
    model.to(device).requires_grad_(True)
    model.color.eval().requires_grad_(False)
    guidance = SemanticGuidance().to(device) if args.svtr_guidance else None
    aux_ctc = AuxiliaryCTC(args.recognition_weights, training).to(device) if args.clearlpr_aux_ctc else None
    auxiliary = aux_ctc if aux_ctc is not None else guidance
    params = [p for p in model.parameters() if p.requires_grad]
    if auxiliary is not None:
        params.extend(auxiliary.parameters())
    warmup = 0
    if guidance is not None:
        warmup = min(1000, ceil(budget / batch))
    rates = {"svtr": 0.0005, "cnn_ctc": 0.001 if args.ctc_scratch else 0.0001, "clearlpr": 0.00003}
    lr = args.learning_rate or (0.001 if upstream else rates[key])
    recovery = {}
    if getattr(args, "_restart", False) and (folder / "last.pt").exists():
        recovery = dict(parent=folder.parent.name, mode="full", files={})
    elif getattr(args, "resume_from", None):
        recovery = json.loads((folder.parent / "run.json").read_bytes())["recovery"]
    completed = recovery.get("after_epoch", 0)
    constant = args.svtr_constant_lr
    if upstream:
        optimizer, scheduler = upstream_ocr(model, lr)
    elif args.svtr_upstream:
        optimizer, scheduler = transfer_optimizer(model, args.recognition_epochs, completed=completed)
        lr = optimizer.defaults["lr"]
    else:
        decay = 0.05 if key == "svtr" else (0.0005 if aux_ctc is not None else 0.005)
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=decay)
        for group in optimizer.param_groups:
            group["initial_lr"] = lr
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, args.recognition_epochs, eta_min=lr if constant else lr / 10, last_epoch=completed - 1
        )
    report = dict(
        stage="ocr",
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
        report.update(recognizer=key, prefer_earlier=True)
    if upstream:
        report.update(objective="ctc", lr_schedule="multi_step", milestones=[60, 80], gamma=0.1)
    if aux_ctc is not None:
        ratio = (args.recipe or {}).get("stages", {}).get("first_ratio", 0.70)
        cutoff = round(args.recognition_epochs * ratio)
        report.update(objective="spatial_aux_ctc", first_epochs=cutoff, aux_ctc_weight=0.30)
    if args.svtr_upstream:
        report.update(
            objective="ctc", lr_schedule="warmup_cosine", planned_epochs=args.recognition_epochs,
            warmup_epochs=min(5, args.recognition_epochs - 1),
        )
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
            folder, model, auxiliary, optimizer, scheduler, report, recovery
        )
        if not 0 <= seen <= budget or (seen != budget and seen % batch):
            raise ValueError("Invalid training cursor")
        checkpoint.save(
            folder, model, auxiliary, optimizer, scheduler, report, seen, total_loss, elapsed, rng_state
        )

    best = max((row["exact"] for row in report["epochs"]), default=-1)
    restart = report.get("restart", {})
    train_reader, val_reader, prefetch = training_readers(device, spec.size, training, validation)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for epoch in range(len(report["epochs"]) + 1, args.recognition_epochs + 1):
            model.train()
            model.color.eval()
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
            for images, numbers, _ in batches(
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
                optimizer.zero_grad(set_to_none=True)
                if aux_ctc is not None:
                    rows = order[seen:seen + len(numbers)]
                    ids = rows[:, 0] if getattr(rows, "ndim", 1) == 2 else rows
                    single = [i for i, idx in enumerate(ids) if not training[idx].double_row]
                    loss = aux_ctc.loss(model, images, numbers, single, adjusted=epoch > cutoff)
                elif guidance is not None:
                    if epoch == 1 and seen < batch * warmup:
                        optimizer.param_groups[0]["lr"] = lr * (seen // batch + 1) / warmup
                    sequence = model.sequence(images)
                    logits = model.text(sequence)
                    # A legacy restart has no trained guidance head. Let it learn before
                    # its random gradients reach the recovered visual features.
                    if epoch - 1 == restart.get("after_epoch") and seen < batch * restart.get(
                        "guidance_detached_steps", 0
                    ):
                        sequence = sequence.detach()
                    loss = 0.1 * sequence_loss(logits, numbers).to(device) + guidance.loss(sequence, numbers)
                else:
                    logits = model.forward_text(images)
                    if spec.ctc:
                        loss = sequence_loss(logits, numbers).to(device)
                    else:
                        loss = torch.nn.functional.cross_entropy(
                            logits.flatten(0, 1), targets(numbers).flatten().to(device)
                        )
                loss.backward()
                if not upstream:
                    torch.nn.utils.clip_grad_norm_(params, 2.0, error_if_nonfinite=True)
                optimizer.step()
                seen += len(numbers)
                total_loss += loss.item() * len(numbers)
                if resumable and (seen == budget or seen % (batch * checkpoint.INTERVAL) == 0):
                    checkpoint.save(
                        folder,
                        model,
                        auxiliary,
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
            score = metrics["exact"]
            if score > best:
                best = score
                report["selected"] = epoch
                model.save(folder / CHECKPOINT_FILES[key])
            checkpoint.write_report(folder, report)
            seen, total_loss, elapsed = 0, 0.0, 0.0
            if resumable:
                checkpoint.save(
                    folder, model, auxiliary, optimizer, scheduler, report, seen, total_loss, elapsed
                )


def train(args, folder):
    name = args.recognizer
    cls = RECOGNITION_MODELS[name]
    model = cls.restore(args.recognition_weights) if args.recognition_weights else cls()
    fit(model, args, folder)
