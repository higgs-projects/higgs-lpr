"""Replay a verified study in an isolated interpreter, keeping its recorded input identities."""

import hashlib
import json
import subprocess
import sys
import tomllib
from contextlib import chdir
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT = Path(__file__).resolve().parents[2]


def run_saved(root, previous, stage, *, reference=None, vision=False):
    archive = root.parent / ".snapshots" / root.name
    if not archive.is_dir():
        return False
    kind = "vision" if vision else "province" if reference else "ocr"
    command = [sys.executable, "-IBu", __file__, kind, stage, str(root), str(previous)]
    if reference:
        command.append(str(reference))
    subprocess.run(command, check=True, stdout=sys.stdout)
    return True


def restore(root, target, kind):
    archive = root.parent / ".snapshots" / root.name
    manifest = "run.json" if kind == "vision" else "plan.json"
    raw = (root / manifest).read_bytes()
    if raw != (archive / manifest).read_bytes():
        raise ValueError(f"Changed study manifest: {root}")
    plan = json.loads(raw)
    meta = plan["metadata"]["cnn_ctc"] if kind == "ocr" else plan
    model_configs = {Path("experiments/ocr") / net / "study.toml" for net in ("cnn_ctc", "spatial_attention", "svtr")}
    recipes = Path("experiments/ocr/recipes")
    # Only materialize files listed in the original manifest. Never import from output.
    for key, base in (("source", "training"), ("experiment_source", "experiments/ocr")):
        for name, digest in meta.get(key, {}).items():
            path = Path(base) / name
            if (
                path.is_absolute()
                or ".." in path.parts
                or not (
                    path.suffix == ".py"
                    or path == Path("training/evaluation/crpd_review.json")
                    or path in model_configs
                    or (path.parent == recipes and path.suffix == ".toml")
                )
            ):
                raise ValueError(f"Invalid snapshot entry: {name}")
            content = (archive / path).read_bytes()
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Changed study source: {path}")
            (target / path).parent.mkdir(parents=True, exist_ok=True)
            (target / path).write_bytes(content)
    if kind == "ocr":
        config = Path("experiments/ocr/study.toml")
        content = (archive / config).read_bytes()
        config_data = tomllib.loads(content.decode())
        if "models" in plan["config"]:
            config_data["models"] = {p.parent.name: tomllib.loads((target / p).read_text()) for p in model_configs}
        if config_data != plan["config"]:
            raise ValueError("Changed study configuration")
        (target / config).write_bytes(content)
    # Older snapshots froze the resolver under training and pinned TOML hashes in the plan.
    # Recreate that layout only inside the isolated replay, never in the live training package.
    legacy = target / "training/recipes/ablation"
    if legacy.is_dir():
        for item in (PROJECT / recipes).glob("*.toml"):
            (legacy / item.name).symlink_to(item)
    # Keep the absolute recipe path and verify the live recipe, lock and data as usual.
    recipe = Path(meta["args"]["recipe"]["path"])
    for path in (Path("uv.lock"), recipe.relative_to(PROJECT)):
        (target / path).parent.mkdir(parents=True, exist_ok=True)
        (target / path).symlink_to(PROJECT / path)
    config = Path("training/datasets.toml")
    bindings = archive / "inputs.json"
    if bindings.is_file():
        inputs = json.loads(bindings.read_bytes())
        raw = (archive / config).read_bytes()
        if hashlib.sha256(raw).hexdigest() != inputs["config_sha256"]:
            raise ValueError("Changed study dataset configuration")
        (target / config).write_bytes(raw)
        return inputs
    (target / config).symlink_to(PROJECT / config)


class SnapshotOutput(type(Path())):
    """Old snapshots look up their inputs directly under OUTPUT, before baselines/ existed."""

    def __truediv__(self, name):
        run = Path(self) / name
        archived = Path(self) / "baselines" / name
        return archived if archived.is_dir() and not run.is_dir() else run


def sampling_module(name):
    """Use the layout of the verified training package in this replay interpreter."""
    root = Path(import_module("training").__file__).parent
    if (root / "sampling/recipe.py").is_file():
        return import_module(f"training.sampling.{name}")
    # Old snapshots contain both the loader and sampler under recipes/.
    return import_module({"recipe": "training.recipes", "sampler": "training.recipes.sampling"}[name])


def bind_saved_inputs(output, plan, kind):
    """Read relocated inputs from disk but compare the original paths in run metadata."""
    meta = plan["metadata"]["cnn_ctc"] if kind == "ocr" else plan
    pinned = meta["args"]["recipe"]
    original = Path(pinned["path"])
    saved = None
    if "sha256" in pinned and (
        not original.is_file() or hashlib.sha256(original.read_bytes()).hexdigest() != pinned["sha256"]
    ):
        recipes = sampling_module("recipe")
        # The same mixed recipe was used for the two spatial studies and the OCR cohort.
        candidates = sorted((output / "baselines").glob("*/recipe.toml"))
        previous = plan.get("config", {}).get("training", {}).get("previous")
        if previous:
            candidates.insert(0, output / previous / "recipe.toml")
        saved = next(
            (p for p in candidates if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == pinned["sha256"]),
            None,
        )
        if not saved:
            raise ValueError("Missing original study recipe")
        load = recipes.load_recipe
        loaded = load(saved)
        if dict(loaded, path=str(original)) != pinned:
            raise ValueError("Baseline recipe differs from the pinned study")
        recipes.load_recipe = lambda name: dict(loaded) if name == original.stem else load(name)

    weights = plan.get("metadata", {}).get("svtr", {}).get("args", {}).get("recognition_weights")
    if not saved and not weights:
        return
    pipeline = import_module("training.pipeline")
    record = pipeline.run_metadata

    def metadata(args, *pos, **kwargs):
        result = record(args, *pos, **kwargs)
        values = result["args"]
        if saved and values.get("recipe") == loaded:
            values["recipe"] = dict(pinned)
        if weights and Path(weights).is_relative_to(output):
            relocated = output / "baselines" / Path(weights).relative_to(output)
            if values.get("recognition_weights") == relocated:
                values["recognition_weights"] = weights
        return result

    pipeline.run_metadata = metadata


def bind_local_inputs(sampling, inputs):
    """Resolve a relocated data root only while the old sampler builds its pool.

    Only used in the isolated replay interpreter. The pinned plan keeps its original
    argument paths and still checks membership, labels, pixels and sampling orders.
    """
    original = Path(inputs["custom"])
    frozen = Path(inputs["frozen"])
    for name, digest in inputs["manifests"].items():
        if hashlib.sha256((frozen / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed archived local manifest: {name}")
    prepare = sampling.prepare

    def sample(args, *pos, **kwargs):
        if getattr(args, "custom", None) != original:
            raise ValueError("Unexpected study input path")
        args.custom = frozen
        try:
            return prepare(args, *pos, **kwargs)
        finally:
            args.custom = original

    sampling.prepare = sample


def launch(target, kind, stage, root, previous, *reference):
    inputs = restore(root, target, kind)
    sys.path.insert(0, str(target))
    import training

    current = (target / "experiments/ocr/spatial_attention").is_dir()
    training.OUTPUT = root.parent if current else SnapshotOutput(root.parent)
    training.PRETRAINED = PROJECT / "training/pretrained"
    training.MODELS = PROJECT / "models"
    manifest = "run.json" if kind == "vision" else "plan.json"
    plan = json.loads((root / manifest).read_bytes())
    bind_saved_inputs(training.OUTPUT, plan, kind)
    if inputs:
        bind_local_inputs(sampling_module("sampler"), inputs)
    print(f"Verified source snapshot for {root.name}", flush=True)
    package = "experiments.ocr"
    if kind != "ocr":
        base = "experiments.ocr" if current else "training.recognition"
        package = f"{base}.spatial_attention.{kind}"
    entry = import_module(f"{package}.__main__")
    if kind == "vision":
        # The original CLI rewrites comparison.json even during a plan check.
        # Some older cohorts now retain only the aggregate results of the prior arms.
        if not current and hasattr(entry, "PRIOR_ARMS") and (root / "comparison.json").exists():
            if stage == "plan":
                _, orders = entry.prepare(entry.settings(root.name), root, previous)
                print(root.name, "verified", len(orders["epochs"]), "orders")
                return
            for arm in entry.PRIOR_ARMS:
                run = previous.with_name(f"{previous.name}-{arm}")
                if not (run / "test.json").exists():
                    raise FileNotFoundError(f"Cannot rebuild the full report without {run}. Use the saved comparison.")
        sys.argv[1:] = [stage, "--run", root.name, "--after", previous.name, "--reference", str(reference[0])]
        # Older vision queues spawn python -m training.benchmark and training evaluate.
        # Their child interpreters must use the same pinned modules and output directory.
        (target / "training/output").symlink_to(root.parent.resolve(), target_is_directory=True)
        (target / "training/pretrained").symlink_to(training.PRETRAINED, target_is_directory=True)
        (target / "models").symlink_to(training.MODELS, target_is_directory=True)
        with chdir(target):
            if current:
                entry.main(replay=True)
            else:
                entry.main()
    else:
        # A plan check must not overwrite the status of a waiting queue.
        def preview(folder, state, **fields):
            print(folder.name, state, fields)

        status = entry.status if stage == "queue" else preview
        # New queue wrappers dispatch snapshots themselves. Enter the verified study directly.
        module = "study" if current else "queue"
        study = import_module(f"{package}.{module}")
        if not current and kind == "province":
            # Only translate the relocated ClearLPR directory, never a different reference.
            recorded = Path(plan["study"]["reference"])
            if (
                recorded.is_relative_to(root.parent)
                and reference[0] == root.parent / "baselines" / recorded.relative_to(root.parent)
            ):
                pin = study.pin

                def pin_reference(path, value):
                    if path == root / "plan.json" and value["study"]["reference"] == str(reference[0]):
                        value["study"]["reference"] = str(recorded)
                    pin(path, value)

                study.pin = pin_reference
        study.execute(root, previous, *reference, stage, status)


if __name__ == "__main__":
    with TemporaryDirectory() as work:
        launch(Path(work), *sys.argv[1:3], *map(Path, sys.argv[3:]))
