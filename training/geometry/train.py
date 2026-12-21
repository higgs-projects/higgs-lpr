"""Two-stage frontal-view supervision for PTN, independent from any OCR weights."""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_small

from training import OUTPUT, ROOT, file_sha256
from training.cli import positive_int
from training.data.manifest import load, samples
from training.data.paths import settings
from training.data.tasks import check_tasks
from training.inference import rectify, session
from training.recognition import cpu_state

from .crop import SIZE, normalize, rectangle
from .ptn import PTN


def pair(sample, offsets):
    """Frontal positives from labelled vertices, coarse negatives from perturbed boxes."""
    image = load(sample.path)
    q = np.float32(sample.corners)
    box = rectangle(q, offsets)
    target = (q - box[0]) * (2 / (box[2] - box[0])) - 1
    front = normalize(rectify(image, q, SIZE))
    coarse = normalize(rectify(image, box, SIZE))
    return front, coarse, target


def batches(pool, data, batch, seed, device, *, training):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(data)) if training else range(len(data))
    for ids in batched(order, batch):
        noise = rng.normal(0, 4, (len(ids), 2, 2)).astype(np.float32)
        pairs = pool.map(pair, (data[i] for i in ids), noise)
        yield tuple(torch.from_numpy(np.stack(items)).to(device) for items in zip(*pairs, strict=True))


def update(optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 2.0, error_if_nonfinite=True)
    optimizer.step()


@torch.no_grad()
def validate(classifier, model, data):
    classifier.eval()
    if model is not None:
        model.eval()
    correct = total = 0
    before = after = 0.0
    for front, coarse, target in data:
        if model is None:
            logits = classifier(torch.cat((front, coarse))).argmax(-1)
            correct += int(logits[: len(front)].sum() + (logits[len(front) :] == 0).sum())
            total += 2 * len(front)
        else:
            corrected, points = model(coarse, details=True)
            correct += int(classifier(corrected).argmax(-1).sum())
            before += float((model.corners.square - target).abs().sum())
            after += float((points - target).abs().sum())
            total += len(front)
    if not total:
        raise ValueError("PTN requires a nonempty validation split")
    if model is None:
        return dict(view_accuracy=correct / total)
    return dict(front_rate=correct / total, box_mae=before / (8 * total), corner_mae=after / (8 * total))


def export(model, path):
    regressor = model.cpu().eval().corners
    sample = torch.linspace(-1, 1, 3 * 24 * 94).reshape(1, 3, 24, 94)
    torch.onnx.export(
        regressor,
        sample,
        str(path),
        opset_version=17,
        dynamo=False,
        input_names=["image"],
        output_names=["corners"],
    )
    onnx.checker.check_model(str(path))
    (actual,) = session(path).run(["corners"], {"image": sample.numpy()})
    np.testing.assert_allclose(actual, regressor(sample).detach().numpy(), atol=2e-5, rtol=1e-4)


def train(
    training, validation, dest, *, device, batch, classifier_epochs, epochs, seed, corner_weight, signatures
):
    if not training or not validation:
        raise ValueError("Empty geometry dataset")
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    work = dest / "geometry"
    work.mkdir(parents=True)
    report = dict(
        device=device,
        data=signatures,
        seed=seed,
        batch=batch,
        corner_weight=corner_weight,
        classifier_epochs=classifier_epochs,
        epochs=epochs,
        classifier=[],
        ptn=[],
        lock=file_sha256(ROOT.parent / "uv.lock"),
    )
    classifier = mobilenet_v3_small(weights=None, num_classes=2).to(device)
    model = PTN().to(device)
    with ThreadPoolExecutor(4) as pool:
        for stage, rounds, net in (("classifier", classifier_epochs, classifier), ("ptn", epochs, model)):
            if stage == "ptn":
                classifier.load_state_dict(
                    torch.load(work / "view.pt", map_location="cpu", weights_only=True)
                )
                classifier.eval().requires_grad_(False)
            optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
            best = -float("inf")
            for epoch in range(1, rounds + 1):
                net.train()
                seen = 0
                total = 0.0
                stream = batches(pool, training, batch, seed + epoch, device, training=True)
                for front, coarse, target in stream:
                    n = len(front)
                    if stage == "classifier":
                        images = torch.cat((front, coarse))
                        labels = (torch.arange(2 * n, device=device) < n).long()
                        loss = F.cross_entropy(classifier(images), labels)
                    else:
                        # Keep a share of already frontal plates to discourage overcorrection.
                        preserve = torch.rand(n, 1, 1, 1, device=device) < 0.5
                        images = torch.where(preserve, front, coarse)
                        fixed, points = model(images, details=True)
                        logits = classifier(fixed)
                        loss = F.cross_entropy(logits, torch.ones(n, device=device, dtype=torch.long))
                        if corner_weight:
                            truth = torch.where(preserve[:, 0], model.corners.square, target)
                            loss = loss + corner_weight * F.smooth_l1_loss(points, truth)
                    update(optimizer, loss)
                    total += loss.item() * n
                    seen += n
                metrics = validate(
                    classifier,
                    model if stage == "ptn" else None,
                    batches(pool, validation, batch, seed, device, training=False),
                )
                score = metrics["view_accuracy"] if stage == "classifier" else -metrics["corner_mae"]
                row = dict(epoch=epoch, plates=seen, loss=total / seen, **metrics)
                report[stage].append(row)
                if score > best:
                    best = score
                    report[stage + "_selected"] = epoch
                    torch.save(cpu_state(net), work / ("view.pt" if stage == "classifier" else "ptn.pt"))
                (work / "fit.json").write_text(json.dumps(report, indent=2))
                print(stage, row, flush=True)
    models = dest / "models"
    models.mkdir()
    export(PTN.restore(work / "ptn.pt"), models / "ptn.onnx")
    report.update(checkpoint=file_sha256(work / "ptn.pt"), onnx=file_sha256(models / "ptn.onnx"))
    (work / "fit.json").write_text(json.dumps(report, indent=2))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--run", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--batch", type=positive_int, default=32)
    parser.add_argument("--classifier-epochs", type=positive_int, default=5)
    parser.add_argument("--epochs", type=positive_int, default=100)
    parser.add_argument("--seed", type=int, default=3912)
    parser.add_argument("--corner-weight", type=float, default=0.0, help="optional extra corner supervision")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run):
        parser.error("Use a new simple run name")
    if not np.isfinite(args.corner_weight) or args.corner_weight < 0:
        parser.error("Corner weight must be nonnegative and finite")
    if (OUTPUT / args.run).exists():
        parser.error("Run already exists")
    data = settings(args.config, root=args.root).tasks["detector"]
    signatures = check_tasks({"detector": data})["detector"]
    train(
        list(samples(data, "train")),
        list(samples(data, "val")),
        OUTPUT / args.run,
        device=args.device,
        epochs=args.epochs,
        batch=args.batch,
        classifier_epochs=args.classifier_epochs,
        seed=args.seed,
        corner_weight=args.corner_weight,
        signatures=signatures,
    )


if __name__ == "__main__":
    main()
