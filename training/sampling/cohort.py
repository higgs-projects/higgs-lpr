"""Rebuild the real mixed pool and isolate validation by plate and parent image."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from training import file_sha256
from training.artifacts import write_json
from training.data.manifest import records
from training.sampling import sampler


def partition(rows, seed, reserved):
    """Keep connected components together even for multiple plates in multiple scenes."""
    parent, images = {}, {}

    def find(key):
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for number, _, digests in rows:
        parent.setdefault(number, number)
        for digest in digests:
            a, b = sorted((find(number), find(images.setdefault(digest, number))))
            parent[b] = a
    numbers, hashes = reserved
    excluded = {find(n) for n, _, ids in rows if n in numbers or hashes.intersection(ids)}
    assignment = {}
    for key in set(map(find, parent)):
        # Stable across manifest reordering. Approximately 5% of components.
        bucket = int.from_bytes(sha256(f"{seed}/{key}".encode()).digest()[:8]) % 20
        assignment[key] = "excluded" if key in excluded else ("dev" if bucket == 0 else "train")
    return np.array([assignment[find(n)] for n, _, _ in rows])


def main_rows(args, split):
    selection = getattr(args, "_main_selection", None) if split == "train" else None
    sources = args.recipe["dataset"]["sources"]
    i = 0
    for _, row in records(args.tasks["recognition"], split):
        if split == "train" and row["source"] not in sources:
            continue
        ids = tuple(row[k] for k in ("sha256", "scene_sha256") if k in row)
        for plate in row["plates"]:
            if selection is None or i in selection:
                yield plate["number"], row["source"], ids
            i += 1


def distribution(numbers, sources):
    return dict(
        plates=len(numbers),
        numbers=len(set(numbers)),
        prefixes=Counter(n[0] for n in numbers),
        source_length=Counter(f"{s}/{len(n)}" for n, s in zip(numbers, sources, strict=True)),
    )


def build_index(args, root, info, baseline_sha256, *, protect_validation=False):
    rows = list(main_rows(args, "train"))
    local = args._source_samples
    origin = (key for key in sampler.EXTERNAL for _ in range(info.get(key, {}).get("images", 0)))
    for key, sample in zip(origin, local, strict=True):
        if not sample.scene_sha256:
            raise ValueError("Missing external image digest")
        rows.append((sample.number, key, (sample.scene_sha256,)))
    if len(rows) != info["real"] or Counter(row[1] for row in rows) != info["sources"]:
        raise ValueError("Sampling and index disagree")
    blocked = set(), set()
    sampler.reserve_benchmarks({args.library_root}, blocked)
    val = list(main_rows(args, "val"))
    val_split = partition(val, args.seed, blocked) if protect_validation else np.full(len(val), "val")
    val_split[val_split != "excluded"] = "val"
    for number, _, ids in val:
        blocked[0].add(number)
        blocked[1].update(ids)
    split = partition(rows, args.seed, blocked)
    split = np.concatenate([split, val_split])
    rows.extend(val)
    numbers = np.array([row[0] for row in rows])
    sources = np.array([row[1] for row in rows])
    stats = {}
    for name in ("train", "dev", "val", "excluded"):
        mask = split == name
        stats[name] = distribution(numbers[mask], sources[mask])
        print(name, stats[name]["plates"], dict(stats[name]["source_length"]), flush=True)
    if not all(stats[k]["plates"] for k in ("train", "dev", "val")):
        raise ValueError("Empty training or validation partition")
    if protect_validation:
        # Check every connected component before exposing any row to the trainer.
        assignments = {}
        for role, (number, _, ids) in zip(split, rows, strict=True):
            if role != "excluded":
                for token in (number, *ids):
                    if assignments.setdefault(token, role) != role:
                        raise ValueError("Overlap between training, development and validation")
    path = root / "index.npz"
    with path.with_suffix(".tmp").open("wb") as out:
        np.savez(out, split=split, numbers=numbers, sources=sources)
    path.with_suffix(".tmp").replace(path)
    write_json(
        root / "split.json",
        dict(
            seed=args.seed,
            baseline_sha256=baseline_sha256,
            index_sha256=file_sha256(path),
            partitions=stats,
        ),
    )


def rotate_strata(order, groups, epoch, rng):
    """Within a capped province, cover small source/length groups before thinning large ones."""
    slots = np.flatnonzero(np.isin(order, np.concatenate(groups)))
    remaining = len(slots)
    rng.shuffle(slots)
    for left, indices in zip(range(len(groups), 0, -1), sorted(groups, key=len), strict=True):
        take = min(len(indices), remaining // left)
        offset = (epoch - 1) * take
        order[slots[remaining - take : remaining]] = indices[(offset + np.arange(take)) % len(indices)]
        remaining -= take


def plan(args, root, index):
    from collections import defaultdict

    train = index["split"] == "train"
    numbers, sources = index["numbers"][train], index["sources"][train]
    support = Counter(n[0] for n in set(numbers))
    settings = args.recipe["sampling"]
    cap = int(settings["samples_per_epoch"] * settings["max_province_share"])
    capped = {p for p, n in Counter(n[0] for n in numbers).items() if n > cap}
    strata = defaultdict(lambda: defaultdict(list))
    for i, (n, s) in enumerate(zip(numbers, sources, strict=True)):
        if n[0] in capped:
            strata[n[0]][s, len(n)].append(i)
    rng = np.random.default_rng(args.seed)
    pools = [[rng.permutation(ids) for ids in groups.values()] for groups in strata.values()]
    folder = root / "sampling"
    folder.mkdir(exist_ok=True)
    epochs, covered = [], np.zeros(len(numbers), dtype=bool)
    with TemporaryDirectory(dir=root) as work:
        base = Path(work) / "mixed"
        for item in sampler.plan_orders(
            numbers,
            len(numbers),
            support,
            np.zeros_like(covered),
            args.recipe,
            args.seed,
            range(1, args.recognition_epochs + 1),
            base,
        ):
            name = f"{item['epoch']}.npy"
            order = np.load(base / name, allow_pickle=False)
            for groups in pools:
                rotate_strata(order, groups, item["epoch"], rng)
            covered[order] = True
            np.save(folder / name, order, allow_pickle=False)
            item.update(
                sha256=file_sha256(folder / name),
                source_length=Counter(
                    f"{s}/{len(n)}" for s, n in zip(sources[order], numbers[order], strict=True)
                ),
            )
            epochs.append(item)
    if not covered.all():
        raise ValueError(f"Incomplete pool coverage: {int(covered.sum())}/{len(numbers)}")
    print("Full training coverage", len(numbers), "epoch 1", dict(epochs[0]["source_length"]), flush=True)
    return dict(
        **distribution(numbers, sources),
        real=len(numbers),
        synthetic=0,
        epochs=epochs,
        samples_per_epoch=settings["samples_per_epoch"],
        seed=args.seed,
        recipe_sha256=args.recipe["sha256"],
        capped=sorted(capped),
        covered=int(covered.sum()),
    )
