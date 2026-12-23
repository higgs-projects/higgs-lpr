"""Build immutable epoch orders for the four OCR trainers, without importing torch."""

import hashlib
import json
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from training import MODELS, PROVINCES, file_sha256
from training.data import cblprd, clpr, custom, glpd
from training.data.library import ARCHIVES
from training.data.library.audit import held_out_rows
from training.data.manifest import SPLITS, canonical_number, number_id, records, samples
from training.data.paths import split_dir

EXTERNAL = ("clpr", "custom")


def real_pool(data, sources, *, external=(), holdout=None, color_ids=()):
    """Reserve all main IDs. A conflict on one plate excludes its entire parent image."""
    ids, hashes, candidates, parents = {}, {}, [], set()
    blocked, seen = holdout or (set(), set())
    for split in SPLITS:
        for path, row in records(data, split):
            source = row.get("source", "custom")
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
                    candidates.append((number, source, parent))
    missing = set(sources or []) - {row[1] for row in candidates} - set(external)
    numbers, counts, selection, excluded = [], Counter(), set(), set()
    for i, (number, source, parent) in enumerate(candidates):
        if parent in parents:
            excluded.add(number)
            continue
        selection.add(i)
        counts[source] += 1
        numbers.append(number)
    if (not numbers and not external) or missing:
        raise ValueError(f"Empty OCR training pool or missing sources: {sorted(missing)}")
    reserved = set(ids).union(blocked), set(hashes).union(seen)
    return numbers, counts, reserved, selection, len(excluded)


def reserve_benchmarks(roots, reserved):
    """Protect complete official splits, including CLPD and rows excluded from mixed manifests."""
    blocked, seen = reserved
    for root in sorted(roots):
        release = root / "metadata/release.json"
        if not release.is_file():
            continue
        protocols = json.loads(release.read_bytes())["benchmarks"]
        for source in ARCHIVES:
            for row in held_out_rows(root, source, protocols[source]):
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


def repeats(rng, number_ids, weights, count, cap):
    """Weighted draws with a shared extra-exposure limit across all views of one plate."""
    remaining = np.full(number_ids.max() + 1, cap, dtype=np.int64)
    if count > np.count_nonzero(np.bincount(number_ids, weights=weights)) * cap:
        raise ValueError("Epoch exceeds max_extra_per_number capacity")
    result = []
    while len(result) < count:
        eligible = weights * (remaining[number_ids] > 0)
        drawn = rng.choice(len(weights), count - len(result), p=eligible / eligible.sum())
        for i in drawn:
            key = number_ids[i]
            if remaining[key]:
                result.append(i)
                remaining[key] -= 1
    return np.asarray(result, dtype=np.int64)


def capped_groups(numbers, real, settings, seed, number_ids, weights):
    """Reserve the synthetic budget first, then rotate oversized provinces across epochs."""
    limit = int(settings["samples_per_epoch"] * settings["max_province_share"])
    fixed = Counter(n[0] for n in numbers[real:])
    if any(fixed[p] > limit for p in PROVINCES):
        raise ValueError("Synthetic quota exceeds max_province_share")
    groups = defaultdict(list)
    for index, number in enumerate(numbers[:real]):
        groups[number[0]].append(index)
    budget = settings["samples_per_epoch"] - fixed.total()
    sizes = {
        p: min(len(group), limit - fixed[p]) if p in PROVINCES else len(group) for p, group in groups.items()
    }
    if sum(sizes.values()) > budget:
        # If the data outgrows the epoch, first cover smaller provinces, sharing the rest equally.
        if budget < len(sizes):
            raise ValueError("Epoch budget cannot cover all represented prefixes")
        left = budget
        for remaining, prefix in zip(range(len(sizes), 0, -1), sorted(sizes, key=sizes.get), strict=True):
            sizes[prefix] = min(sizes[prefix], left // remaining)
            left -= sizes[prefix]
    rng = np.random.default_rng(seed)
    pools = []
    for p, indices in sorted(groups.items()):
        order = rng.permutation(indices)
        room = limit - fixed[p] if p in PROVINCES else len(order)
        take = sizes[p]
        _, ids = np.unique(number_ids[order], return_inverse=True)
        capacity = min(room - take, (ids.max() + 1) * settings["max_extra_per_number"])
        pools.append((order, take, ids, capacity, weights[order]))
    return pools


def capped_draws(rng, pools, budget, epoch, cap):
    base = []
    for order, take, *_ in pools:
        offset = (epoch - 1) * take
        base.append(order[(offset + np.arange(take)) % len(order)])
    base = np.concatenate(base)
    extra = budget - len(base)
    capacities = np.array([pool[3] for pool in pools])
    masses = np.array([pool[4].sum() for pool in pools])
    if not 0 <= extra <= capacities.sum():
        raise ValueError("Infeasible epoch budget for max_province_share and max_extra_per_number")
    quotas = np.zeros(len(pools), dtype=np.int64)
    while left := extra - int(quotas.sum()):
        active = masses * (quotas < capacities)
        quotas += np.minimum(rng.multinomial(left, active / active.sum()), capacities - quotas)
    drawn = [
        order[repeats(rng, ids, weights, count, cap)]
        for (order, _, ids, _, weights), count in zip(pools, quotas, strict=True)
        if count
    ]
    return base, np.concatenate(drawn) if drawn else np.empty(0, dtype=np.int64)


def plan_orders(numbers, real, support, hard, recipe, seed, epochs, folder):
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
    for epoch in epochs:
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
        file = folder / f"{epoch}.npy"
        np.save(file, order, allow_pickle=False)
        yield dict(
            epoch=epoch,
            draws=len(order),
            prefixes=Counter(numbers[i][0] for i in order),
            hard_draws=int(hard[base].sum() + hard[drawn].sum()),
            base=len(base),
            extra=len(drawn),
            rotated_out=real - len(base),
            sha256=file_sha256(file),
        )


def isolation(args, data, run, previous):
    """Collect holdouts independently of the sources a recipe will train on."""
    from training.data.versions import freeze

    root = getattr(args, "library_root", split_dir(data, "train").resolve().parent.parent.parent)
    paths = dict(getattr(args, "holdouts", {}))
    # Explicit split paths in the same shared library retain its evaluation boundary.
    if (root / "metadata/release.json").is_file():
        for name in EXTERNAL:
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
    if hasattr(args, "custom"):
        if getattr(args, "resume_from", None):
            previous = run.parent / args.resume_from
        paths["custom"] = freeze(args.custom, run, getattr(args, "custom_from", None) or previous)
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
    _, color_ids, _ = custom.sources(None, reserved, colors, crpd_crops=root / "datasets/crpd/crops")
    catalog = None
    if "custom" in paths:
        folders, extra_ids, files = custom.sources(paths["custom"], reserved, [])
        color_ids.update(extra_ids)
        catalog = paths["custom"], folders, files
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
    return reserved, color_ids, catalog, report


def prepare(args, data, run, epochs, *, previous=None):
    recipe = args.recipe
    path = Path(recipe["path"])
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != recipe["sha256"]:
        raise ValueError("Recipe changed after argument parsing")
    (run / "recipe.toml").write_bytes(raw)
    sources = recipe["dataset"].get("sources")
    train_digest = file_sha256(split_dir(data, "train") / "labels.jsonl")
    external = [key for key in EXTERNAL if hasattr(args, key)]
    holdout, color_ids, custom_catalog, isolation_info = isolation(args, data, run, previous)
    numbers, counts, reserved, selection, excluded = real_pool(
        data, sources, external=external, holdout=holdout, color_ids=color_ids
    )
    del holdout
    isolation_info["excluded_main_numbers"] = excluded
    if args.action == "train":
        args._main_selection = selection
    quota = recipe.get("synthetic", {}).get("samples_per_epoch", 0)
    local, details = [], {}
    for key in external:
        if key == "clpr":
            pool, details[key] = clpr.collect(args.clpr, args.library_root / "originals", reserved, color_ids)
            details[key]["excluded_main_numbers"] = excluded
        else:
            catalog, folders, files = custom_catalog
            pool, details[key] = custom.collect(
                catalog,
                reserved,
                folders,
                color_ids,
                files,
                args.rectification,
                images=getattr(args, key).resolve(),
            )
        counts[key] += len(pool)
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
    info["epochs"] = list(
        plan_orders(numbers, real, support, hard, recipe, args.seed, epochs, run / "sampling")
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
    if file_sha256(split_dir(data, "train") / "labels.jsonl") != meta["train_manifest_sha256"]:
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
