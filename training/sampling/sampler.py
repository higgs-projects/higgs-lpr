"""Build immutable epoch orders for the OCR trainers, without importing torch."""

import hashlib
import json
from collections import Counter
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from training import PROVINCES, file_sha256
from training.data import cblprd, custom
from training.data.library import ARCHIVES
from training.data.library.audit import corrected_holdout, held_out_rows
from training.data.manifest import REF_SCHEMA, SPLITS, canonical_number, manifest_rows, number_id, records
from training.data.paths import split_dir

from .balanced import plan_balanced, stratum


def real_pool(data, sources, *, holdout=None, color_ids=(), strata=None):
    """Reserve all main IDs. A conflict on one plate excludes its entire parent image."""
    ids, hashes, candidates, parents = {}, {}, [], set()
    blocked, seen = holdout or (set(), set())
    for split in SPLITS:
        for path, row in records(data, split):
            source = row.get("source", "standalone")
            digest = row.get("sha256") or file_sha256(path)
            parent = row.get("scene_sha256", digest)
            if hashes.setdefault(digest, split) != split:
                raise ValueError("Image crosses OCR splits")
            if hashes.setdefault(parent, split) != split:
                raise ValueError("Parent image crosses OCR splits")
            for plate in row["plates"]:
                number = canonical_number(plate["number"])
                if ids.setdefault(number, split) != split:
                    raise ValueError("Plate number crosses OCR splits")
                if split != "train":
                    continue
                if number in blocked or digest in seen or parent in seen or number_id(number) in color_ids:
                    parents.add(parent)
                if sources is None or source in sources:
                    if source == "cblprd":
                        raise ValueError("Use the synthetic section for generated samples")
                    group = stratum(row, plate) if strata is not None else None
                    candidates.append((number, source, parent, group))
    missing = set(sources or []) - {row[1] for row in candidates}
    numbers, counts, selection, excluded = [], Counter(), set(), set()
    for i, (number, source, parent, group) in enumerate(candidates):
        if parent in parents:
            excluded.add(number)
            continue
        if strata is not None:
            strata.append(group)
        selection.add(i)
        counts[source] += 1
        numbers.append(number)
    if not numbers or missing:
        raise ValueError(f"Empty OCR training pool or missing sources: {sorted(missing)}")
    reserved = set(ids).union(blocked), set(hashes).union(seen)
    return numbers, counts, reserved, selection, len(excluded)


def reserve_benchmarks(roots, reserved):
    """Protect complete official splits, including rows excluded from mixed manifests."""
    blocked, seen = reserved
    for root in sorted(roots):
        release = root / "metadata/release.json"
        if not release.is_file():
            continue
        # Preserve internal validation and test identities even with an explicit training directory.
        for split in ("val", "test"):
            for row in manifest_rows(root / "manifests/recognition" / split, split):
                seen.add(row["sha256"])
                seen.add(row.get("scene_sha256", row["sha256"]))
                blocked.update(canonical_number(p["number"]) for p in row["plates"])
        protocols = json.loads(release.read_bytes())["benchmarks"]
        for source in ARCHIVES:
            for row in chain(held_out_rows(root, source, protocols[source]), corrected_holdout(root, source)):
                seen.add(row["sha256"])
                blocked.update(p["number"] for p in row["plates"] if p["number"])


def plan_baseline(numbers, total, seed, epochs, folder):
    """Visit each real plate once, fill the budget uniformly, then shuffle."""
    real = len(numbers)
    extra = total - real
    if extra < 0:
        raise ValueError(f"Need samples_per_epoch >= {real} to include all selected training plates")
    folder.mkdir()
    for epoch in epochs:
        rng = np.random.default_rng([seed, epoch])
        order = np.concatenate((np.arange(real), rng.integers(real, size=extra))).astype("<i8")
        rng.shuffle(order)
        file = folder / f"{epoch}.npy"
        np.save(file, order, allow_pickle=False)
        yield dict(
            epoch=epoch,
            draws=total,
            prefixes=Counter(numbers[i][0] for i in order),
            base=real,
            extra=extra,
            # SVTR resume compares the entire baseline sampling record.
            hard_draws=0,
            rotated_out=0,
            sha256=file_sha256(file),
        )


def isolation(args, data):
    """Collect holdouts independently of the sources a recipe will train on."""

    root = getattr(args, "library_root", split_dir(data, "train").resolve().parent.parent.parent)
    paths = dict(getattr(args, "holdouts", {}))
    # Explicit split paths in the same shared library retain its evaluation boundary.
    if (root / "metadata/release.json").is_file():
        folder = root / "datasets/custom"
        if folder.is_dir():
            paths.setdefault("custom", folder)
    registry = root / "metadata/local.json"
    if registry.is_file():
        local = json.loads(registry.read_bytes())
        entry = local["custom"]
        folder = root / entry["path"]
        if file_sha256(folder / "dataset.json") != entry["sha256"]:
            raise ValueError("Changed local release: custom")
        paths.setdefault("custom", folder)
    reserved = set(), set()
    roots = {root, split_dir(data, "train").resolve().parent.parent.parent}
    synthetic = {paths.get("cblprd"), args.cblprd} - {None}
    roots.update(folder.parent.parent for folder in synthetic if folder.parts[-2:] == ("datasets", "cblprd"))
    reserve_benchmarks(roots, reserved)
    for folder in synthetic:
        cblprd.reserve(folder, reserved)
    colors = [root / "manifests/color", root / "datasets/plate_color",
              getattr(args, "color_data", None), getattr(args, "color", None)]
    color_ids = custom.reserve(paths.get("custom"), reserved, colors)
    blocked, seen = reserved
    digest = hashlib.sha256()
    for group in (blocked, seen, color_ids):
        digest.update(json.dumps(sorted(group), separators=(",", ":")).encode())
    report = dict(
        version=1,
        sha256=digest.hexdigest(),
        main_splits={s: file_sha256(split_dir(data, s) / "labels.jsonl") for s in ("val", "test")},
        numbers=len(blocked),
        images=len(seen),
        number_hashes=len(color_ids),
    )
    # Colour-only views can carry just a number digest. Filter the same known holdouts.
    color = getattr(args, "color", None)
    if color:
        protected = color_ids.union(map(number_id, blocked))
        args._color_excluded = {
            row["sha256"]
            for _, row in records(color, "train")
            if row["sha256"] in seen or row["plates"][0].get("number_sha256") in protected
        }
    return reserved, color_ids, report


def training_digest(data):
    """A reference-only OCR split inherits labels from its paired detection manifest."""
    path = split_dir(data, "train") / "labels.jsonl"
    with path.open("rb") as stream:
        first = json.loads(next(stream, b"{}"))
    digest = file_sha256(path)
    if first.get("schema") == REF_SCHEMA:
        scene = path.parents[2] / "detection/train/labels.jsonl"
        return hashlib.sha256((digest + file_sha256(scene)).encode()).hexdigest()
    return digest


def add_openits(args, numbers, strata, reserved, color_ids):
    """Append only the published functional set, rechecking current evaluation boundaries."""
    root = getattr(args, "library_root", None)
    if not root or "openits" not in args.recipe:
        return None
    folder = root / "datasets/openits"
    if not folder.exists():
        return None
    meta = json.loads((folder / "dataset.json").read_bytes())
    digest = file_sha256(folder / "train/labels.jsonl")
    if digest != meta["manifests"]["train"]:
        raise ValueError("Changed OpenITS training manifest")
    blocked, seen = reserved
    excluded = []
    start = len(numbers)
    for i, (_, row) in enumerate(records(folder, "train")):
        if (row["source"] != "openits" or row["origin_split"] != "functional" or "excluded" in row
                or row["kind"] != "scene" or len(row["plates"]) != 1):
            raise ValueError("Expected a single OpenITS functional plate")
        plate = row["plates"][0]
        number = canonical_number(plate["number"])
        if number in blocked or number_id(number) in color_ids or row["sha256"] in seen:
            excluded.append(i)
            continue
        numbers.append(number)
        strata.append(stratum(row, plate))
        blocked.add(number)
        seen.add(row["sha256"])
    return dict(sha256=digest, included=len(numbers) - start, excluded=excluded)


def prepare(args, data, run, epochs):
    recipe = args.recipe
    path = Path(recipe["path"])
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != recipe["sha256"]:
        raise ValueError("Recipe changed after argument parsing")
    (run / "recipe.toml").write_bytes(raw)
    sources = recipe["dataset"].get("sources")
    train_digest = training_digest(data)
    holdout, color_ids, isolation_info = isolation(args, data)
    strata = [] if recipe["sampling"]["strategy"] == "source_balanced" else None
    numbers, counts, reserved, selection, excluded = real_pool(
        data, sources, holdout=holdout, color_ids=color_ids, strata=strata
    )
    del holdout
    isolation_info["excluded_main_numbers"] = excluded
    if args.action == "train":
        args._main_selection = selection
    supplement = add_openits(args, numbers, strata, reserved, color_ids)
    if supplement:
        counts["openits"] = supplement["included"]
    real = len(numbers)
    support = Counter(n[0] for n in set(numbers))
    # The upstream OCR loader shuffles the manifest once, without filling a fixed budget.
    total = real if getattr(args, "ctc_upstream", False) else recipe["sampling"]["samples_per_epoch"]
    info = dict(
        real=real,
        isolation=isolation_info,
        distinct_numbers=sum(support.values()),
        sources=counts,
        distinct_per_province={p: support[p] for p in PROVINCES},
        train_manifest_sha256=train_digest,
        recipe_sha256=recipe["sha256"],
        rectification=args.rectification,
        synthetic=0,
        samples_per_epoch=total,
        seed=args.seed,
    )
    folder = run / "sampling"
    if strata is None:
        info["epochs"] = list(plan_baseline(numbers, total, args.seed, epochs, folder))
        info["extra"] = total - real
        return info

    manifest = run / "cblprd.jsonl"
    if supplement:
        info["openits"] = supplement
    info["cblprd"] = cblprd.prepare(
        args.cblprd, data, manifest, None, args.seed, reserved=reserved, color_ids=color_ids
    )
    with manifest.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            plate = row["plates"][0]
            numbers.append(plate["number"])
            strata.append(stratum(row, plate))
    info["synthetic_prefixes"] = Counter(n[0] for n in numbers[real:])
    info["synthetic"] = len(numbers) - real
    info["total_epochs"] = args.recognition_epochs
    info["epochs"] = list(
        plan_balanced(
            numbers, real, strata, recipe, args.seed, epochs, args.recognition_epochs,
            folder, reserved[0], color_ids, supplement=counts["openits"],
        )
    )
    return info


def preview(args):
    data = args.tasks.get("recognition", args.data)
    with TemporaryDirectory() as folder:
        return prepare(args, data, Path(folder), [args.epoch])


def check_pool(run, data):
    """Row indices refer to the precise preflight manifests, including their original order."""
    meta = json.loads((run / "run.json").read_bytes())["sampling"]
    if training_digest(data) != meta["train_manifest_sha256"]:
        raise ValueError("OCR training manifest changed after sampling")
    if meta["synthetic"] and file_sha256(run / "cblprd.jsonl") != meta["cblprd"]["sha256"]:
        raise ValueError("Synthetic manifest changed after sampling")
    return meta.get("openits")


def epoch_order(run, epoch, size):
    """Consume exactly the order recorded before training, including in a spawned worker."""
    meta = json.loads((run / "run.json").read_bytes())["sampling"]
    file = run / "sampling" / f"{epoch}.npy"
    if size != meta["real"] + meta["synthetic"] or file_sha256(file) != meta["epochs"][epoch - 1]["sha256"]:
        raise ValueError("Training pool or sampling order changed")
    return np.load(file, allow_pickle=False)
