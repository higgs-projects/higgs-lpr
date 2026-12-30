"""Build immutable epoch orders for the four OCR trainers, without importing torch."""

import hashlib
import json
from collections import Counter
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from training import MODELS, PROVINCES, file_sha256
from training.data import cblprd, clpr, custom, glpd
from training.data.library import ARCHIVES
from training.data.library.audit import corrected_holdout, held_out_rows
from training.data.manifest import REF_SCHEMA, SPLITS, canonical_number, number_id, records, samples
from training.data.paths import split_dir

from .province import capped_draws, capped_groups, repeats

EXTERNAL = ("clpr",)


def real_pool(data, sources, *, external=(), holdout=None, color_ids=(), rows=None):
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
                    if source in ("cblprd", "glpd"):
                        raise ValueError("Use the synthetic section for generated samples")
                    candidates.append((number, source, parent, digest))
    missing = set(sources or []) - {row[1] for row in candidates} - set(external)
    numbers, counts, selection, excluded = [], Counter(), set(), set()
    for i, (number, source, parent, digest) in enumerate(candidates):
        if parent in parents:
            excluded.add(number)
            continue
        if rows is not None:
            rows.append((number, source, (digest, parent)))
        selection.add(i)
        counts[source] += 1
        numbers.append(number)
    if (not numbers and not external) or missing:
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
        protocols = json.loads(release.read_bytes())["benchmarks"]
        for source in ARCHIVES:
            for row in chain(held_out_rows(root, source, protocols[source]), corrected_holdout(root, source)):
                seen.add(row["sha256"])
                blocked.update(p["number"] for p in row["plates"] if p["number"])


def mine(data, sources, recognizer, scenes, rectification, local=(), selection=None):
    """A fixed reference recognizer scores train crops only, independent of the network being fitted."""
    from training.inference import RecognitionModel

    model = RecognitionModel(MODELS, recognizer=recognizer, threads=1)
    flags = []
    main = samples(
        data, "train", sources=sources, scenes=scenes, rectification=rectification, selection=selection
    )
    for sample in chain(main, local):
        text, _, _ = model.read(sample.read(model.size))
        flags.append(text != sample.number)
    return np.asarray(flags), file_sha256(model.path)


def plan_orders(numbers, real, support, hard, recipe, seed, epochs, folder, *, adjuster=None):
    """Order the common pool once per epoch. Validation never enters this function."""
    settings = recipe["sampling"]
    extra = settings["samples_per_epoch"] - len(numbers)
    balanced = settings["strategy"] == "province_balanced"
    pools = None
    if balanced:
        # Divide by the number of views, so a number seen in many frames gets one vote.
        ids = {}
        number_ids = np.array([ids.setdefault(n, len(ids)) for n in numbers[:real]])
        weights = np.array([support[n[0]] ** -0.75 if n[0] in PROVINCES else 0.0 for n in numbers[:real]])
        weights /= np.bincount(number_ids)[number_ids]
        if rule := recipe.get("hard_examples"):
            weights[hard] *= rule["weight"]
        if "max_province_share" in settings:
            pools = capped_groups(numbers, real, settings, seed, number_ids, weights)

    folder.mkdir()
    # Scene/special replacement protects first visits across epochs. A preview of epoch N
    # must replay prior visits, but need not write the earlier arrays.
    requested = set(epochs)
    for epoch in range(1, max(requested) + 1) if adjuster is not None else sorted(requested):
        rng = np.random.default_rng([seed, epoch])
        base = np.arange(real)
        if pools:
            budget = settings["samples_per_epoch"] - (len(numbers) - real)
            base, drawn = capped_draws(rng, pools, budget, epoch, settings["max_extra_per_number"])
        elif balanced:
            drawn = repeats(rng, number_ids, weights, extra, settings["max_extra_per_number"])
        else:
            drawn = rng.integers(real, size=extra)
        order = np.concatenate((base, np.arange(real, len(numbers)), drawn)).astype("<i8")
        rng.shuffle(order)
        details = {}
        if adjuster is not None:
            eligible = order < real
            selected = adjuster.apply(order[eligible], recipe, seed, epoch)
            order[eligible] = selected
            if epoch not in requested:
                continue
            details["resampled"] = adjuster.describe(selected)
        file = folder / f"{epoch}.npy"
        np.save(file, order, allow_pickle=False)
        yield dict(
            epoch=epoch,
            draws=len(order),
            prefixes=Counter(numbers[i][0] for i in order),
            hard_draws=int(hard[order[order < real]].sum()),
            **details,
            base=len(base),
            extra=len(drawn),
            rotated_out=real - len(base),
            sha256=file_sha256(file),
        )


def isolation(args, data):
    """Collect holdouts independently of the sources a recipe will train on."""

    root = getattr(args, "library_root", split_dir(data, "train").resolve().parent.parent.parent)
    paths = dict(getattr(args, "holdouts", {}))
    # Explicit split paths in the same shared library retain its evaluation boundary.
    if (root / "metadata/release.json").is_file():
        for name in (*EXTERNAL, "custom"):
            folder = root / "datasets" / name
            if folder.is_dir():
                paths.setdefault(name, folder)
    registry = root / "metadata/local.json"
    if registry.is_file():
        local = json.loads(registry.read_bytes())
        entry = local["custom"]
        folder = root / entry["path"]
        if file_sha256(folder / "dataset.json") != entry["sha256"]:
            raise ValueError("Changed local release: custom")
        paths.setdefault("custom", folder)
    for key in EXTERNAL:
        if hasattr(args, key):
            paths[key] = getattr(args, key)
    reserved = set(), set()
    roots = {root, split_dir(data, "train").resolve().parent.parent.parent}
    if args.cblprd:
        roots.add(args.cblprd.parent.parent.parent)
    reserve_benchmarks(roots, reserved)
    releases = {}
    if "clpr" in paths:
        folder = paths["clpr"]
        info = clpr.check(folder, root / "originals", index_only=not hasattr(args, "clpr"))
        releases["clpr"] = info["index_sha256"]
        clpr.reserve(folder, reserved)
    for folder in {paths.get("cblprd"), args.cblprd} - {None}:
        cblprd.reserve(folder, reserved)
    colors = [root / "manifests/color", getattr(args, "color_data", None), getattr(args, "color", None)]
    color_ids = custom.reserve(paths.get("custom"), reserved, colors, crpd_crops=root / "datasets/crpd/crops")
    blocked, seen = reserved
    digest = hashlib.sha256()
    for group in (blocked, seen, color_ids):
        digest.update(json.dumps(sorted(group), separators=(",", ":")).encode())
    report = dict(
        version=1,
        sha256=digest.hexdigest(),
        releases=releases,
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


def prepare(args, data, run, epochs):
    recipe = args.recipe
    path = Path(recipe["path"])
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != recipe["sha256"]:
        raise ValueError("Recipe changed after argument parsing")
    (run / "recipe.toml").write_bytes(raw)
    sources = recipe["dataset"].get("sources")
    train_digest = training_digest(data)
    external = [key for key in EXTERNAL if hasattr(args, key)]
    holdout, color_ids, isolation_info = isolation(args, data)
    rows = [] if "scene" in recipe or "special" in recipe else None
    numbers, counts, reserved, selection, excluded = real_pool(
        data, sources, external=external, holdout=holdout, color_ids=color_ids, rows=rows
    )
    del holdout
    isolation_info["excluded_main_numbers"] = excluded
    if args.action == "train":
        args._main_selection = selection
    quota = recipe.get("synthetic", {}).get("samples_per_epoch", 0)
    local, details = [], {}
    for key in external:
        pool, details[key] = clpr.collect(args.clpr, args.library_root / "originals", reserved, color_ids)
        details[key]["excluded_main_numbers"] = excluded
        counts[key] += len(pool)
        if rows is not None:
            rows.extend(
                (item.number, key, (item.scene_sha256,) if item.scene_sha256 else ()) for item in pool
            )
        local.extend(pool)
    numbers.extend(sample.number for sample in local)
    if args.action == "train":
        args._source_samples = local
    real = len(numbers)
    if not real:
        raise ValueError("No eligible OCR training images")
    support = Counter(n[0] for n in set(numbers))
    settings = recipe["sampling"]
    total = settings["samples_per_epoch"]
    extra = total - real - quota
    if extra < 0 and "max_province_share" not in settings:
        raise ValueError(f"Need samples_per_epoch >= {real + quota} to include all selected training plates")
    info = dict(
        real=real,
        isolation=isolation_info,
        distinct_numbers=sum(support.values()),
        sources=counts,
        distinct_per_province={p: support[p] for p in PROVINCES},
        train_manifest_sha256=train_digest,
        recipe_sha256=recipe["sha256"],
        rectification=args.rectification,
        synthetic=quota,
        samples_per_epoch=total,
        seed=args.seed,
    )
    info.update(details)
    if quota:
        key = recipe["synthetic"]["source"]
        manifest = run / (key + ".jsonl")
        if key == "glpd":
            info[key] = glpd.prepare(
                args.glpd, args.library_root / "originals", manifest, quota, args.seed, reserved, color_ids
            )
        else:
            info[key] = cblprd.prepare(
                args.cblprd,
                data,
                manifest,
                None,
                args.seed,
                quota=quota,
                support=support,
                reserved=reserved,
                color_ids=color_ids,
            )
        with manifest.open(encoding="utf-8") as stream:
            numbers.extend(row["plates"][0]["number"] for row in map(json.loads, stream))
        info["synthetic_prefixes"] = Counter(n[0] for n in numbers[real:])
    del reserved

    hard = np.zeros(real, dtype=bool)
    if rule := recipe.get("hard_examples"):
        hard, digest = mine(
            data, sources, rule["recognizer"], args.scenes, args.rectification, local, selection
        )
        info["reference_sha256"] = digest
        info["hard_plates"] = int(hard.sum())
    adjuster = None
    if rows is not None:
        from .scene import Sampler

        origins = np.asarray([source for _, source, _ in rows])
        flags = np.zeros(real, dtype=np.int32)
        if "scene" in recipe:
            from .cohort import partition
            from .quality import encode_groups, measure

            # Match the visual study: calibrate on train only, never on its dev partition.
            train = partition(rows, args.seed, (set(), set())) == "train"
            stream = samples(
                data,
                "train",
                sources=sources,
                scenes=args.scenes,
                rectification=args.rectification,
                selection=selection,
            )
            groups, info["quality_thresholds"] = measure(chain(stream, local), numbers[:real], origins, train)
            flags = encode_groups(groups)
        adjuster = Sampler(
            np.asarray(numbers[:real]),
            origins,
            flags,
            recipe.get("special", {}).get("characters", ""),
            settings["max_extra_per_number"],
        )
    info["epochs"] = list(
        plan_orders(
            numbers, real, support, hard, recipe, args.seed, epochs, run / "sampling", adjuster=adjuster
        )
    )
    info["extra"] = info["epochs"][0]["extra"]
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
    key = "glpd" if "glpd" in meta else "cblprd"
    if meta["synthetic"] and file_sha256(run / (key + ".jsonl")) != meta[key]["sha256"]:
        raise ValueError("Synthetic manifest changed after sampling")


def epoch_order(run, epoch, size):
    """Consume exactly the order recorded before training, including in a spawned worker."""
    meta = json.loads((run / "run.json").read_bytes())["sampling"]
    file = run / "sampling" / f"{epoch}.npy"
    if size != meta["real"] + meta["synthetic"] or file_sha256(file) != meta["epochs"][epoch - 1]["sha256"]:
        raise ValueError("Training pool or sampling order changed")
    return np.load(file, allow_pickle=False)
