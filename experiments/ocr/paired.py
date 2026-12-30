"""Run independent fine-tunes with identical row indices across architectures."""

from concurrent.futures import ThreadPoolExecutor
from itertools import batched, chain
from time import monotonic

import numpy as np
import torch

from training import file_sha256
from training.artifacts import read, verify, write_json
from training.data.manifest import samples
from training.recognition import INPUTS, WEIGHTS, cpu_state
from training.recognition.color import fine_tune
from training.recognition.export import RECOGNITION_MODELS, export
from training.recognition.images import inputs
from training.recognition.labels import targets
from training.recognition.layers import ctc
from training.recognition.layers.color import class_weights, color_loss
from training.recognition.train import validate
from training.sampling.augmentation import augmented_batches
from training.sampling.samples import training_samples

from .inputs import rebuild
from .spatial_attention.ablation import atomic_save, load, supervised_loss
from .spatial_attention.vision.train import initial_model, optimizer_for


def cache_ctc(args, previous, folder, numbers):
    """One native BGR cache for both CTC models. Check row identity against the mixed pool."""
    path = folder / "bgr.npy"
    labels = folder / "color.npy"
    seal = folder / "cache.json"
    if not seal.is_file():
        rebuild(args, previous)
        args.data = args.tasks["recognition"]
        stream = chain(
            training_samples(args, previous),
            samples(args.data, "val", scenes=args.scenes, rectification=args.rectification),
        )
        temp = folder / "bgr.tmp"
        pixels = np.lib.format.open_memmap(
            temp, mode="w+", dtype=np.uint8, shape=(len(numbers), *ctc.SIZE[::-1], 3)
        )
        colors = np.empty(len(numbers), dtype=np.int64)
        with ThreadPoolExecutor(max_workers=2) as pool:
            for batch in batched(zip(range(len(numbers)), stream, strict=True), 128):
                ids, items = zip(*batch)
                for i, sample, image in zip(
                    ids, items, pool.map(lambda s: s.read(ctc.SIZE), items), strict=True
                ):
                    if sample.number != numbers[i]:
                        raise ValueError(f"Crop order mismatch at {i}")
                    pixels[i] = image
                    colors[i] = sample.color
                if (ids[-1] + 1) % 16384 == 0:
                    print("Native crops", ids[-1] + 1, flush=True)
        pixels.flush()
        del pixels
        temp.replace(path)
        np.save(labels, colors, allow_pickle=False)
        write_json(seal, {k.name: file_sha256(k) for k in (path, labels)})
    else:
        for k in (path, labels):
            verify(k, read(seal)[k.name])
    return np.load(path, mmap_mode="r", allow_pickle=False), np.load(labels, allow_pickle=False)


def batches(data, order, args, *, deformation=None, epoch=0, recipe=None):
    images, numbers, colors = data
    spec = INPUTS[args.recognizer]
    for ids, frames in augmented_batches(
        images,
        order,
        args.recognition_batch,
        seed=args.seed,
        epoch=epoch,
        deformation=deformation,
        recipe=recipe,
    ):
        if spec.ctc:
            x = torch.from_numpy(np.stack([ctc.normalize(im) for im in frames]))
        else:
            x = inputs(frames)
        yield x.contiguous().to(args.recognition_device), numbers[ids].tolist(), torch.from_numpy(colors[ids])


def setup(args, older):
    torch.manual_seed(args.seed)
    key = args.recognizer
    if key == "spatial_attention":
        model = initial_model(args, older)
        config = args.study_optimizer
        if config.get("prefix"):
            model.spatial.slot_context.configure_prefix(config["prefix"])
        opt = optimizer_for(model, config["unfreeze"], context_lr=config.get("context_lr", 1e-5))
        minimum = 0
    else:
        model = RECOGNITION_MODELS[key].restore(args.recognition_weights, args.recognition_device)
        lr = args.study_optimizer["learning_rate"]
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.study_optimizer["weight_decay"])
        minimum = lr / 10
    return (
        model,
        opt,
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.recognition_epochs, eta_min=minimum),
    )


def train_epoch(args, model, opt, weights, stream, budget, epoch):
    spatial = args.recognizer == "spatial_attention"
    model.train(not spatial)
    params = [p for p in model.parameters() if p.requires_grad]
    start = monotonic()
    total = seen = 0
    for x, numbers, labels in stream:
        opt.zero_grad(set_to_none=True)
        if spatial:
            slots = model.spatial.extract(model.trunk(x))
            loss = supervised_loss(model.spatial(slots), targets(numbers).to(x.device))
        else:
            model.color.train(bool((labels >= 0).any()))
            logits, scores = model(x)
            loss = ctc.sequence_loss(logits, numbers).to(x.device) + 0.2 * color_loss(scores, labels, weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0, error_if_nonfinite=True)
        opt.step()
        total += loss.item() * len(numbers)
        seen += len(numbers)
        if seen == len(numbers) or seen % 8192 == 0 or seen == budget:
            print(
                args.recognizer,
                epoch,
                seen,
                "/",
                budget,
                f"loss={total / seen:.6f}",
                f"{seen / (monotonic() - start):.1f} plates/s",
                flush=True,
            )
    if seen != budget:
        raise ValueError("Incomplete training epoch")
    return total / seen


def train_epochs(
    args, root, run, older, arm, data, orders, n, *, deformation=None, recipe=None, validator=None
):
    folder = run / "recognition"
    model, opt, scheduler = setup(args, older)
    weights = class_weights(torch.from_numpy(data[2][:n])).to(args.recognition_device)
    validation = np.arange(n, len(data[1]))
    if not len(validation) or len(orders) != args.recognition_epochs:
        raise ValueError("Invalid split or schedule")
    last = folder / "last.pt"
    digest = file_sha256(run / "run.json")
    report = dict(
        network=args.recognizer,
        arm=arm,
        device=args.recognition_device,
        epochs=[],
        selected=0,
        samples=n,
        seed=args.seed,
        batch=args.recognition_batch,
        learning_rates=[g["lr"] for g in opt.param_groups],
    )
    best = None
    if last.exists():
        state = load(last)
        if state["manifest"] != digest:
            raise ValueError("Checkpoint configuration changed")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        report, best = state["report"], state["best"]
        print("Restored epoch", len(report["epochs"]), flush=True)
    for item in orders[len(report["epochs"]) :]:
        epoch = item["epoch"]
        torch.manual_seed(args.seed + epoch)
        file = getattr(args, "order_folder", root / "sampling" / arm) / f"{epoch}.npy"
        verify(file, item["sha256"])
        order = np.load(file, allow_pickle=False)
        if epoch != len(report["epochs"]) + 1 or order.min() < 0 or order.max() >= n:
            raise ValueError("Order crosses validation or skips an epoch")
        start = monotonic()
        stream = batches(data, order, args, deformation=deformation, epoch=epoch, recipe=recipe)
        loss = train_epoch(args, model, opt, weights, stream, item["draws"], epoch)
        scheduler.step()
        if validator is None:
            row = validate(model, batches(data, validation, args), INPUTS[args.recognizer], by_province=True)
        else:
            row = validator(model, args, data)
        row.update(epoch=epoch, loss=loss, trained=len(order), seconds=monotonic() - start)

        def rank(r):
            return (r.get("selection_score", 0), r["exact"], r["correct_color"])

        if best is None or rank(row) > rank(report["epochs"][report["selected"] - 1]):
            report["selected"] = epoch
            best = {k: v.clone() for k, v in cpu_state(model).items()}
        report["epochs"].append(row)
        atomic_save(
            dict(
                manifest=digest,
                model=cpu_state(model),
                optimizer=opt.state_dict(),
                scheduler=scheduler.state_dict(),
                report=report,
                best=best,
            ),
            last,
        )
        write_json(folder / "validation.json", report)
        print("validation", epoch, row["exact"], "/", row["plates"], flush=True)
    write_json(folder / "validation.json", report)
    model.load_state_dict(best)
    return model


def fit(args, root, run, older, arm, data, meta, *, validator=None):
    folder, staging, models = run / "recognition", run / "staging", run / "models"
    folder.mkdir(exist_ok=True, parents=True)
    manifest = run / "run.json"
    checkpoint = folder / WEIGHTS[args.recognizer].name
    if manifest.exists():
        saved = read(manifest)
        if any(saved[k] != v for k, v in meta.items()):
            raise ValueError(f"Changed configuration in {run.name}")
        if "artifacts" in saved:
            verify(checkpoint, saved["checkpoints"]["recognition"])
            for name, digest in saved["artifacts"].items():
                verify((models if models.exists() else staging) / name, digest)
            if not models.exists():
                staging.rename(models)
            return
    else:
        write_json(manifest, meta)
    verify(args.recognition_weights, meta["initial"]["recognition"])
    schedule = meta["sampling"]
    model = train_epochs(
        args,
        root,
        run,
        older,
        arm,
        data,
        schedule["epochs"],
        schedule["real"],
        recipe=meta["study"]["recipe"],
        validator=validator,
    )
    if args.color:
        torch.manual_seed(args.seed)
        spec = INPUTS[args.recognizer]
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
    if args.recognizer == "spatial_attention":
        atomic_save(cpu_state(model), checkpoint)
    else:
        model.save(checkpoint)
    staging.mkdir(exist_ok=True)
    export(checkpoint, staging, recognizer=args.recognizer)
    write_json(
        manifest,
        dict(
            meta,
            checkpoints={"recognition": file_sha256(checkpoint)},
            artifacts={p.name: file_sha256(p) for p in staging.iterdir()},
        ),
    )
    staging.rename(models)
    print("Exported", run.name, flush=True)
