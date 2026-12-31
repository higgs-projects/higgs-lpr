"""Full-network checkpoints. SVTR also supports recovery into a separate run."""

import json

import torch

from training import file_sha256
from training.recognition import CHECKPOINT_FILES

INTERVAL = 512
SVTR_BEST = CHECKPOINT_FILES["svtr"]


def verify_parent(parent, meta, best_only):
    previous = json.loads((parent / "run.json").read_bytes())
    current = json.loads(json.dumps(meta, default=str))
    if previous["args"].get("svtr_constant_lr", False) != current["args"].get("svtr_constant_lr", False):
        raise ValueError("Cannot resume: SVTR learning rate schedule changed")
    if previous["args"].get("svtr_upstream", False) != current["args"].get("svtr_upstream", False):
        raise ValueError("Cannot resume: SVTR transfer optimizer changed")
    for key in ("data", "sampling", "rectification", "color", "uv_lock_sha256", "packages"):
        if previous.get(key) != current.get(key):
            raise ValueError(f"Cannot resume: {key} changed")
    for key in (
        "recognizer",
        "recognition_epochs",
        "recognition_batch",
        "recognition_device",
        "svtr_guidance",
        "seed",
        "color_epochs",
    ):
        if previous["args"][key] != current["args"][key]:
            raise ValueError(f"Cannot resume: {key} changed")
    if previous["args"]["target"] != "recognition":
        raise ValueError("Expected an SVTR recognition run")
    folder = parent / "recognition"
    files = [SVTR_BEST, "validation.json"] if best_only else ["last.pt"]
    info = dict(
        parent=parent.name,
        mode="best" if best_only else "full",
        files={key: file_sha256(folder / key) for key in files},
    )
    if best_only:
        info["after_epoch"] = json.loads((folder / "validation.json").read_bytes())["selected"]
    return info


def atomic_save(data, path):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def write_report(folder, report):
    tmp = folder / "validation.json.tmp"
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    tmp.replace(folder / "validation.json")


def device_rng(device):
    if str(device) == "cpu":
        return torch
    return getattr(torch, str(device))


def save(folder, model, auxiliary, optimizer, scheduler, report, seen, loss, seconds, augmentation=None):
    best = folder / CHECKPOINT_FILES[report.get("recognizer", "svtr")]
    state = dict(
        model=model.state_dict(),
        guidance=auxiliary.state_dict() if "guidance" in report else None,
        aux_ctc=auxiliary.state_dict() if report.get("objective") == "spatial_aux_ctc" else None,
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict(),
        cpu_rng=torch.get_rng_state(),
        rng=device_rng(report["device"]).get_rng_state(),
        report=report,
        augmentation=augmentation,
        seen=seen,
        loss=loss,
        seconds=seconds,
        best=torch.load(best, map_location="cpu", weights_only=True) if report["epochs"] else None,
    )
    atomic_save(state, folder / "last.pt")


def restore(folder, model, auxiliary, optimizer, scheduler, report, info):
    """Return the cursor for the next update, including the partial epoch's loss sum."""
    source = folder.parent.parent / info["parent"] / "recognition"
    for name, digest in info["files"].items():
        if file_sha256(source / name) != digest:
            raise ValueError("Recovery files changed during startup")
    if info["mode"] == "best":
        history = json.loads((source / "validation.json").read_bytes())
        epoch = history["selected"]
        limit = report.get("planned_epochs") or scheduler.T_max
        if not 1 <= epoch < limit or (source / "color.json").exists():
            raise ValueError("Expected an interrupted OCR run with a selected epoch")
        best = torch.load(source / SVTR_BEST, map_location="cpu", weights_only=True)
        if any(best.get(k) != v for k, v in model.metadata().items()):
            raise ValueError("Incompatible SVTR checkpoint")
        model.load_state_dict(best["state_dict"])
        history["epochs"] = history["epochs"][:epoch]
        history["restart"] = dict(
            after_epoch=epoch,
            optimizer="reset",
            guidance_detached_steps=history.get("guidance", {}).get("warmup_steps", 0),
        )
        seen, loss, seconds, augmentation = 0, 0.0, 0.0, None
    else:
        state = torch.load(source / "last.pt", map_location="cpu", weights_only=True)
        history, best = state["report"], state["best"]
        augmentation = state.get("augmentation")
        model.load_state_dict(state["model"])
        if auxiliary is not None:
            name = "aux_ctc" if report.get("objective") == "spatial_aux_ctc" else "guidance"
            auxiliary.load_state_dict(state[name])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu_rng"])
        device_rng(report["device"]).set_rng_state(state["rng"])
        seen, loss, seconds = state["seen"], state["loss"], state["seconds"]
    if any(report[k] != history.get(k) for k in report if k != "epochs"):
        raise ValueError("Incompatible training configuration")
    completed = len(history["epochs"])
    if scheduler.last_epoch != completed or any(
        row["epoch"] != i for i, row in enumerate(history["epochs"], start=1)
    ):
        raise ValueError("Inconsistent epoch history")
    if best is not None:
        atomic_save(best, folder / CHECKPOINT_FILES[report.get("recognizer", "svtr")])
    report.update(history)
    write_report(folder, report)
    print(
        "OCR recovery",
        info["mode"],
        "completed",
        completed,
        "next offset",
        seen,
        "learning rate",
        optimizer.param_groups[0]["lr"],
        flush=True,
    )
    return seen, loss, seconds, augmentation
