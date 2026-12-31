"""Fine-tune the heads, caching frozen features only for unaugmented inputs."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from itertools import batched

import torch
import torch.nn.functional as F

from training import ALPHABET
from training.data.manifest import crops
from training.evaluation.metrics import ProvinceMetrics
from training.sampling.sampler import epoch_order
from training.sampling.samples import training_samples

from .. import CLEARLPR_WEIGHTS, INPUTS
from ..augmentation import Augmenter, enabled
from ..color import fine_tune
from ..images import inputs
from ..labels import targets, truth
from ..layers.color import class_weights, color_loss
from ..loading import training_readers
from ..sequence_metrics import sequence_counts
from .net import ClearLPR, widen_context


def joint_loss(char_logits, char_labels, reference_logits, color_logits, color_labels, weights):
    loss = F.cross_entropy(char_logits, char_labels)
    # Empty masks would produce NaN for batches without reliable supervision.
    correct = reference_logits.argmax(1) == char_labels
    alignment = F.kl_div(
        (char_logits / 1.5).log_softmax(-1), (reference_logits / 1.5).softmax(-1), reduction="none"
    ).sum(-1)
    loss = loss + 0.21 * (alignment * correct).sum() / correct.sum().clamp_min(1)
    return loss + color_loss(color_logits, color_labels, weights)


@torch.no_grad()
def extract_features(model, samples, split):
    """Cache on the host so the entire dataset never needs to fit on the accelerator."""
    device = next(model.parameters()).device
    batches = []
    seen = 0
    for batch in batched(samples, 64):
        images, numbers, colors = zip(*batch)
        rgb = inputs([image[:, :, ::-1].copy() for image in images]).to(device)
        slots, moments = model.extract(rgb)
        reference = model.spatial(slots)
        batches.append((slots.cpu(), moments.cpu(), reference.cpu(), targets(numbers), torch.tensor(colors)))
        seen += len(batch)
        if seen == 64 or seen % 8192 == 0:
            print("clearlpr", split, "features", seen, device, flush=True)
    if not batches:
        raise ValueError("Recognition training requires labelled plates in both train and val.")
    return [torch.cat(part) for part in zip(*batches)]


def online_inputs(recipe):
    return enabled(recipe) or bool(recipe and "province_cutmix" in recipe)


def train(args, folder):
    device = args.recognition_device
    checkpoint = folder / CLEARLPR_WEIGHTS.name
    model = ClearLPR.restore(args.recognition_weights, device)
    if not args.color_only:
        rows = training_samples(args, folder.parent)
        if online_inputs(args.recipe):
            training = list(rows)
        else:
            size = INPUTS[args.recognizer].size
            training = extract_features(model, ((p.read(size), p.number, p.color) for p in rows), "train")
        validation = extract_features(
            model,
            crops(
                args.data,
                "val",
                scenes=args.scenes,
                size=INPUTS[args.recognizer].size,
                rectification=args.rectification,
            ),
            "val",
        )
        fit_heads(model, args, folder, training, validation)
        del training, validation
    if args.color:
        if not args.color_only:
            model = ClearLPR.restore(checkpoint, device)
        fine_tune(
            model,
            args.color,
            folder,
            args.color_epochs,
            args.recognition_batch,
            excluded=getattr(args, "_color_excluded", ()),
        )
        model.save(checkpoint)


@torch.no_grad()
def validate(model, data, batch, *, by_province=False, by_sequence=False):
    model.eval()
    provinces = ProvinceMetrics() if by_province else None
    device = next(model.parameters()).device
    slots, moments, _, labels, colors = data
    exact = correct_color = 0
    details = Counter()
    for start in range(0, len(labels), batch):
        i = slice(start, start + batch)
        logits, color_logits = model.classify(slots[i].to(device), moments[i].to(device))
        ids = logits.argmax(-1).cpu()
        matches = (ids == labels[i]).all(1)
        exact += int(matches.sum())
        if provinces or by_sequence:
            expected, predicted = truth(labels[i].numpy()), truth(ids.numpy())
            if provinces:
                provinces.update(expected, predicted, matches.tolist())
            if by_sequence:
                for target, guess in zip(expected, predicted, strict=True):
                    sequence_counts(details, target, guess)
                details["internal_pad"] += int(((ids[:, :-1] == 0) & (ids[:, 1:] != 0)).any(1).sum())
        correct_color += int((color_logits.argmax(-1).cpu() == colors[i]).sum())
    row = dict(
        plates=len(labels), exact=exact, color_labels=int((colors >= 0).sum()), correct_color=correct_color
    )
    if by_sequence:
        row["sequence"] = dict(details)
    if provinces:
        row.update(provinces.report(row))
    return row


def fit_heads(model, args, folder, train_data, val_data):
    online = online_inputs(args.recipe)
    if online:
        # Preserve the original head for the alignment term, even if the student is widened.
        reference_head = deepcopy(model.spatial).eval().requires_grad_(False)
        colors = torch.tensor([row.color for row in train_data])
        reader, _, prefetch = training_readers(
            args.recognition_device, INPUTS[args.recognizer].size, train_data
        )
    else:
        slots, moments, reference, labels, colors = train_data
    device = args.recognition_device
    # Keep the same minibatch order in matched width comparisons.
    with torch.random.fork_rng(devices=[]):
        widen_context(model, args.recognition_width)
    weights = class_weights(colors).to(device)
    model.requires_grad_(False)
    modules = (model.spatial.slot_context, model.spatial.classifier, model.color)
    groups = [
        {"params": module.requires_grad_(True).parameters(), "lr": lr}
        for module, lr in zip(modules, (0.00015, 0.00032, 0.003), strict=True)
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.recognition_epochs, eta_min=0.00001)
    best = (-1, -1)
    history = []
    report = dict(network=type(model).__name__, device=device, epochs=history)

    def features(order, epoch):
        if not online:
            for ids in order.split(args.recognition_batch):
                yield (
                    colors[ids],
                    labels[ids],
                    slots[ids].to(device),
                    moments[ids].to(device),
                    reference[ids].to(device),
                )
            return
        augment = Augmenter(args.recipe, args.seed, epoch) if enabled(args.recipe) else None
        with ThreadPoolExecutor(max_workers=4) as pool:
            for images, numbers, ids in reader.batches(
                order.numpy(), args.recognition_batch, pool, prefetch=prefetch
            ):
                batch_colors = colors[ids]
                if augment is not None:
                    images = augment(images, ids, batch_colors)
                rgb = images[:, :, :, ::-1].copy()
                # Only the context, classifier and colour head receive gradients.
                with torch.no_grad():
                    visual, moments_batch = model.extract(inputs(rgb).to(device))
                    original = reference_head(visual)
                yield batch_colors, targets(numbers), visual, moments_batch, original

    for epoch in range(1, args.recognition_epochs + 1):
        model.color.train()
        order = (
            torch.from_numpy(epoch_order(folder.parent, epoch, len(colors)))
            if args.recipe
            else torch.randperm(len(colors))
        )
        for batch_colors, expected, visual, moments_batch, original in features(order, epoch):
            model.color.train(bool((batch_colors >= 0).any()))
            logits, color_logits = model.classify(visual, moments_batch)
            loss = joint_loss(
                logits.reshape(-1, len(ALPHABET)),
                expected.flatten().to(device),
                original.reshape(-1, len(ALPHABET)),
                color_logits,
                batch_colors,
                weights,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
        row = dict(
            epoch=epoch, **validate(model, val_data, args.recognition_batch, by_province=bool(args.recipe))
        )
        if args.recipe:
            row["trained"] = len(order)
        history.append(row)
        print("recognition", {k: v for k, v in row.items() if k != "provinces"}, flush=True)
        score = row["exact"], row["correct_color"]
        if score > best:
            best = score
            report["selected"] = epoch
            model.save(folder / CLEARLPR_WEIGHTS.name)
        (folder / "validation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
