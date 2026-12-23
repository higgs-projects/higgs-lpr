"""Run an already pinned study against its own verified Python sources.

A waiting process still holds its queue lock. Keep that process as the supervisor and
load the saved modules in a clean interpreter, without mixing two revisions in sys.modules.
"""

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
    # Only materialize files listed in the original manifest. Never import from output.
    for key, base in (("source", "training"), ("experiment_source", "experiments/ocr")):
        for name, digest in meta.get(key, {}).items():
            path = Path(base) / name
            if (
                path.is_absolute()
                or ".." in path.parts
                or (path.suffix != ".py" and path != Path("training/evaluation/crpd_review.json"))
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
        if tomllib.loads(content.decode()) != plan["config"]:
            raise ValueError("Changed study configuration")
        (target / config).write_bytes(content)
    # New studies also pin the named sampling and augmentation recipes in their plan.
    folder = Path("training/recipes/ablation")
    if (target / folder).is_dir():
        for item in (PROJECT / folder).glob("*.toml"):
            (target / folder / item.name).symlink_to(item)
    # Keep the absolute recipe path and verify the live recipe, lock and data as usual.
    recipe = Path(meta["args"]["recipe"]["path"])
    for path in (Path("uv.lock"), recipe.relative_to(PROJECT)):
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

    training.OUTPUT = root.parent
    training.PRETRAINED = PROJECT / "training/pretrained"
    training.MODELS = PROJECT / "models"
    if inputs:
        bind_local_inputs(import_module("training.recipes.sampling"), inputs)
    print(f"Verified source snapshot for {root.name}", flush=True)
    current = (target / "experiments/ocr/spatial_attention").is_dir()
    package = "experiments.ocr"
    if kind != "ocr":
        base = "experiments.ocr" if current else "training.recognition"
        package = f"{base}.spatial_attention.{kind}"
    entry = import_module(f"{package}.__main__")
    if kind == "vision":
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
        import_module(f"{package}.{module}").execute(root, previous, *reference, stage, status)


if __name__ == "__main__":
    with TemporaryDirectory() as work:
        launch(Path(work), *sys.argv[1:3], *map(Path, sys.argv[3:]))
