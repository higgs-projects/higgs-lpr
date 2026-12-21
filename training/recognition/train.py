"""Full training of CNN-CTC, SVTR and TransLPRNet using the same sample protocol."""

import json
from concurrent.futures import ThreadPoolExecutor
from itertools import batched

import numpy as np
import torch

from training import COLORS
from training.data.manifest import samples

from . import INPUTS, WEIGHTS
from .cnn_ctc.net import CNNCTC
from .color import fine_tune
from .images import inputs
from .labels import decode, targets
from .layers import ctc
from .layers.color import class_weights, color_loss
from .layers.ctc import sequence_loss
from .samples import training_samples
from .svtr.net import SVTR
from .translprnet.net import TransLPRNet, text_loss

MODELS = {"cnn_ctc": CNNCTC, "svtr": SVTR, "translprnet": TransLPRNet}


def batches(data, batch, device, pool, spec, *, shuffle=False):
    indices = torch.randperm(len(data)).tolist() if shuffle else range(len(data))
    for group in batched(indices, batch):
        items = [data[i] for i in group]
        images = pool.map(lambda item: item.read(spec.size), items)
        if spec.ctc:
            pixels = torch.from_numpy(np.stack([ctc.normalize(im) for im in images])).contiguous()
        else:
            pixels = inputs([im[:, :, ::-1].copy() for im in images]).contiguous()
        labels = torch.tensor([item.color for item in items])
        yield pixels.to(device), [item.number for item in items], labels


@torch.inference_mode()
def validate(model, batches, spec):
    model.eval()
    plates = exact = labeled = correct = 0
    for images, numbers, labels in batches:
        logits, colors = model(images)
        if logits.shape != (len(numbers), spec.steps, len(spec.alphabet)):
            raise ValueError("Incompatible sequence output")
        if spec.ctc:
            predicted = [ctc.decode(ids) for ids in logits.argmax(-1).cpu().numpy()]
        else:
            predicted = decode(logits.cpu().numpy())
        exact += sum(text == expected for text, expected in zip(predicted, numbers, strict=True))
        plates += len(numbers)
        labeled += int((labels >= 0).sum())
        correct += int((colors.argmax(-1).cpu() == labels).sum())
    return dict(plates=plates, exact=exact, color_labels=labeled, correct_color=correct)


def fit(model, args, folder):
    key = args.recognizer
    spec = INPUTS[key]
    device, batch = args.recognition_device, args.recognition_batch
    training = list(training_samples(args, folder.parent))
    validation = list(samples(args.data, "val"))
    if not training or not validation:
        raise ValueError("Training and validation both require labelled plates")

    labels = torch.tensor([item.color for item in training])
    weights = class_weights(labels).to(device)
    model.to(device).requires_grad_(True)
    lr = 0.001 if args.ctc_scratch else 0.0001
    if key == "translprnet":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        lr = 0.0005 if key == "svtr" else lr
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=0.05 if key == "svtr" else 0.005
        )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.recognition_epochs, eta_min=lr / 10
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
    best = (-1, -1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for epoch in range(1, args.recognition_epochs + 1):
            model.train()
            seen = 0
            total_loss = 0.0
            for images, numbers, colors in batches(training, batch, device, pool, spec, shuffle=True):
                # Leave colour BatchNorm statistics and optimizer state untouched without labels.
                model.color.train(bool((colors >= 0).any()))
                optimizer.zero_grad(set_to_none=True)
                if spec.ctc:
                    logits, scores = model(images)
                    ocr = sequence_loss(logits, numbers).to(device)
                else:
                    labels_text = targets(numbers).to(device)
                    logits, scores = model(images, labels_text)
                    ocr = text_loss(logits, labels_text)
                loss = ocr + 0.2 * color_loss(scores, colors, weights)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
                optimizer.step()
                seen += len(numbers)
                total_loss += loss.item() * len(numbers)
                if seen % (batch * 100) == 0:
                    print(key, epoch, seen, "/", len(training), total_loss / seen, flush=True)
            scheduler.step()
            metrics = validate(model, batches(validation, batch, device, pool, spec), spec)
            row = dict(epoch=epoch, trained=seen, loss=total_loss / seen, **metrics)
            report["epochs"].append(row)
            print(key, row, flush=True)
            score = metrics["exact"], metrics["correct_color"]
            if score > best:
                best = score
                report["selected"] = epoch
                model.save(folder / WEIGHTS[key].name)
            (folder / "validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))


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
        )
        model.save(path)
