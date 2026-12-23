"""Train independent heads in a matched study. No reference scores or teacher inference."""

import json
import shutil
import time

import torch
import torch.nn.functional as F

from training import file_sha256
from training.artifacts import write_json
from training.recipes.sampling import epoch_order
from training.recognition import SPATIAL_ATTENTION_WEIGHTS, cpu_state
from training.recognition.color import fine_tune
from training.recognition.export import export
from training.recognition.layers.color import class_weights, color_loss
from training.recognition.spatial_attention.net import SpatialAttention
from training.recognition.spatial_attention.train import validate

from ..sources import experiment_sources

ARMS = ("color", "context", "heads", "length", "repeat", "both")
BEST = SPATIAL_ATTENTION_WEIGHTS.name


def supervised_loss(logits, labels, *, length=0.0, repeat=0.0):
    """Padding is a class, not a CTC separator. Preserve legitimate repeated symbols."""
    loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
    if length:
        # Learn whether each position is occupied, including premature internal padding.
        occupied = torch.logsumexp(logits[..., 1:], dim=-1) - logits[..., 0]
        loss = loss + length * F.binary_cross_entropy_with_logits(occupied, labels.ne(0).float())
    if repeat:
        left, right = labels[:, :-1], labels[:, 1:]
        valid = (left != 0) & (right != 0)
        # Is the right-hand character a copy of the preceding ground-truth character?
        copied = logits[:, 1:].softmax(-1).gather(-1, left.unsqueeze(-1)).squeeze(-1)
        prob = torch.where(left == right, copied, 1 - copied)
        penalty = -prob.clamp_min(1e-7).log()
        loss = loss + repeat * (penalty * valid).sum() / valid.sum().clamp_min(1)
    return loss


def atomic_save(value, path):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def options(arm):
    if arm not in ARMS:
        raise ValueError(f"Unknown experiment {arm}")
    return dict(
        arm=arm,
        length=0.5 if arm in ("length", "both") else 0.0,
        repeat=0.5 if arm in ("repeat", "both") else 0.0,
    )


def optimizer_for(model, arm):
    model.eval().requires_grad_(False)
    if arm == "color":
        modules = [(model.color, 0.003)]
    else:
        modules = [(model.spatial.slot_context, 0.00015)]
        if arm != "context":
            modules.append((model.spatial.classifier, 0.00032))
    return torch.optim.AdamW(
        [{"params": block.requires_grad_(True).parameters(), "lr": lr} for block, lr in modules],
        weight_decay=0.005,
    )


def train_arm(model, args, folder, data, validation, config):
    slots, moments, _, labels, colors = data
    device = args.recognition_device
    arm = config["arm"]
    color_only = arm == "color"
    weights = class_weights(colors).to(device)
    optimizer = optimizer_for(model, arm)
    params = [p for p in model.parameters() if p.requires_grad]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.recognition_epochs, eta_min=1e-5)
    report = dict(network="SpatialAttention", device=device, epochs=[], selected=0, **config)
    last = folder / "last.pt"
    if last.exists():
        state = load(last)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu_rng"])
        if device == "mps":
            torch.mps.set_rng_state(state["mps_rng"])
        report = state["report"]
        atomic_save(state["best"], folder / BEST)
        print("Restored epoch", len(report["epochs"]), flush=True)
    for epoch in range(len(report["epochs"]) + 1, args.recognition_epochs + 1):
        order = torch.from_numpy(epoch_order(folder.parent, epoch, len(labels)))
        model.color.train(color_only)
        start = time.monotonic()
        seen = 0
        total = torch.zeros((), device=device)
        for indices in order.split(args.recognition_batch):
            if color_only:
                loss = color_loss(model.color(moments[indices].to(device)), colors[indices], weights)
            else:
                logits = model.spatial(slots[indices].to(device))
                loss = supervised_loss(
                    logits, labels[indices].to(device), length=config["length"], repeat=config["repeat"]
                )
            if loss.requires_grad:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 2.0, error_if_nonfinite=True)
                optimizer.step()
            seen += len(indices)
            total += loss.detach() * len(indices)
            if seen % 8192 == 0 or seen == len(order) or seen == args.recognition_batch:
                mean = total.item() / seen
                seconds = time.monotonic() - start
                print(
                    f"spatial_attention {epoch} {seen} / {len(order)} loss={mean:.6f} "
                    f"{seen / seconds:.1f} plates/s",
                    flush=True,
                )
        scheduler.step()
        row = validate(model, validation, 256, by_province=True, by_sequence=True)
        row.update(epoch=epoch, trained=seen, loss=mean, seconds=seconds)
        score = (row["exact"], row["correct_color"])
        prior = report["epochs"][report["selected"] - 1] if report["selected"] else None
        if prior is None or score > (prior["exact"], prior["correct_color"]):
            atomic_save(cpu_state(model), folder / BEST)
            report["selected"] = epoch
        report["epochs"].append(row)
        atomic_save(
            dict(
                model=cpu_state(model),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                report=report,
                best=load(folder / BEST),
                cpu_rng=torch.get_rng_state(),
                mps_rng=torch.mps.get_rng_state() if device == "mps" else None,
            ),
            last,
        )
        write_json(folder / "validation.json", report)
        print("validation", epoch, row["exact"], "/", row["plates"], row["sequence"], flush=True)


def fit(args, root, arm):
    config = options(arm)
    run = root.with_name(f"{root.name}-{arm}")
    folder = run / "recognition"
    meta = json.loads((root / "run.json").read_bytes())
    if meta.get("experiment_source") != experiment_sources("heads"):
        raise ValueError("Changed SpatialAttention study source")
    if meta["initial"]["recognition"] != file_sha256(args.recognition_weights):
        raise ValueError("Initial weights changed")
    for split in ("train", "val"):
        if file_sha256(root / f"{split}.pt") != meta["study"]["features"][split]:
            raise ValueError(f"Invalid {split} cache")
    torch.manual_seed(args.seed)
    model = SpatialAttention.restore(args.recognition_weights, args.recognition_device)
    if arm != "color":
        color = root.with_name(root.name + "-color")
        shared = color / "recognition" / BEST
        digest = json.loads((color / "run.json").read_bytes())["checkpoints"]["recognition"]
        if file_sha256(shared) != digest:
            raise ValueError("Shared color model changed")
        model.color.load_state_dict({k[6:]: v for k, v in load(shared).items() if k.startswith("color.")})
        config["color_checkpoint"] = digest
    meta["args"].update(run=run.name, color_only=arm == "color")
    meta["study"].update(config, cache=root.name, preparation_sha256=file_sha256(root / "run.json"))
    manifest = run / "run.json"
    if manifest.exists():
        saved = json.loads(manifest.read_bytes())
        if any(saved[k] != meta[k] for k in meta):
            raise ValueError("Refusing to resume with different study settings")
        if (run / "models").exists():
            print("Already exported", run)
            return
    else:
        folder.mkdir(parents=True)
        shutil.copytree(root / "sampling", run / "sampling")
        shutil.copyfile(root / "recipe.toml", run / "recipe.toml")
        write_json(manifest, meta)
    print("MPS study", run.name, config, flush=True)
    train_arm(model, args, folder, load(root / "train.pt"), load(root / "val.pt"), config)
    if arm == "color":
        model.load_state_dict(load(folder / BEST))
        fine_tune(model, args.color, folder, args.color_epochs, args.recognition_batch)
        atomic_save(cpu_state(model), folder / BEST)
    staging = run / "staging"
    staging.mkdir(exist_ok=True)
    export(folder / BEST, staging, recognizer=args.recognizer)
    meta["checkpoints"] = {"recognition": file_sha256(folder / BEST)}
    meta["artifacts"] = {p.name: file_sha256(p) for p in staging.iterdir()}
    write_json(manifest, meta)
    staging.rename(run / "models")
    print("Exported", run / "models", flush=True)
