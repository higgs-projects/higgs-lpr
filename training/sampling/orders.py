"""Paired sampling with a full-pool coverage guarantee and common training budgets."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from training import PROVINCES, file_sha256
from training.artifacts import write_json
from training.sampling.sampler import epoch_order, plan_orders
from training.sampling.scene import Sampler


def make_orders(root, old, numbers, sources, quality, base, recipes, epochs):
    """Share orders by effective cap and scene rule. Each replacement protects first visits."""
    n = len(numbers)
    seed = base["dataset"].get("seed", 3912)
    settings = base["sampling"]
    special = {r["special"]["characters"] for r in recipes.values() if "special" in r}
    if len(special) > 1:
        raise ValueError("Special plate definitions must agree for comparable counts")
    sampler = Sampler(numbers, sources, quality, next(iter(special), ""), settings["max_extra_per_number"])
    support = Counter(s[0] for s in set(numbers))
    seen = {k: np.zeros(n, dtype=bool) for k in recipes}
    info = {k: [] for k in recipes}
    with TemporaryDirectory(dir=root) as tmp:
        schedules = {}
        for recipe in recipes.values():
            policy = recipe["sampling"]
            cap = policy["max_province_share"]
            if policy != settings and cap not in schedules:
                folder = Path(tmp) / str(cap)
                schedules[cap] = plan_orders(
                    numbers.tolist(),
                    n,
                    support,
                    np.zeros(n, dtype=bool),
                    recipe,
                    seed,
                    range(1, epochs + 1),
                    folder,
                )
        for epoch in range(1, epochs + 1):
            orders = {settings["max_province_share"]: epoch_order(old, epoch, n)}
            for cap, schedule in schedules.items():
                row = next(schedule)
                orders[cap] = np.load(Path(tmp) / str(cap) / f"{row['epoch']}.npy", allow_pickle=False)
            adjusted = {}
            for arm, recipe in recipes.items():
                cap = recipe["sampling"]["max_province_share"]
                ids = sampler.apply(orders[cap], recipe, seed, epoch, cache=adjusted)
                if len(ids) != settings["samples_per_epoch"] or ids.min() < 0 or ids.max() >= n:
                    raise ValueError("Invalid training budget or index")
                seen[arm][ids] = True
                desc = sampler.describe(ids)
                if any(desc["prefixes"].get(p, 0) > int(len(ids) * cap) for p in PROVINCES):
                    raise ValueError("Province cap exceeded")
                path = root / "sampling" / arm / f"{epoch}.npy"
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.with_suffix(".tmp").open("wb") as out:
                    np.save(out, ids, allow_pickle=False)
                path.with_suffix(".tmp").replace(path)
                info[arm].append(dict(epoch=epoch, sha256=file_sha256(path), **desc))
            print("planned epoch", epoch, flush=True)
    if not all(mask.all() for mask in seen.values()):
        raise ValueError("Training pool was not covered")
    write_json(root / "orders.json", dict(covered=n, arms=info))
    return info


def shared_orders(root, rows, recipes, epochs, seed):
    """Plan once per index policy. Image-only changes share the exact same files."""
    train = rows["split"] == "train"
    n = int(train.sum())
    if not n or not train[:n].all():
        raise ValueError("Training rows must form a contiguous prefix")
    numbers = rows["numbers"][:n]
    support = Counter(s[0] for s in set(numbers))
    schedules = {}
    for name, recipe in recipes.items():
        if any(k in recipe for k in ("synthetic", "special", "hard_examples")):
            raise ValueError("Expected only real samples with optional scene stratification")
        key = (tuple(sorted(recipe["sampling"].items())), recipe.get("scene", {}).get("fraction"))
        if key not in schedules:
            adjuster = None
            if "scene" in recipe:
                adjuster = Sampler(
                    numbers,
                    rows["sources"][:n],
                    rows["quality"][:n],
                    "",
                    recipe["sampling"]["max_extra_per_number"],
                )
            dest = root / name
            seen = np.zeros(n, dtype=bool)
            history = []
            for item in plan_orders(
                numbers.tolist(),
                n,
                support,
                np.zeros(n, dtype=bool),
                recipe,
                seed,
                range(1, epochs + 1),
                dest,
                adjuster=adjuster,
            ):
                ids = np.load(dest / f"{item['epoch']}.npy", allow_pickle=False)
                if len(ids) != recipe["sampling"]["samples_per_epoch"] or ids.min() < 0 or ids.max() >= n:
                    raise ValueError("Invalid sampling budget or validation leakage")
                seen[ids] = True
                history.append(item)
            if not seen.all():
                raise ValueError("Incomplete training coverage")
            schedules[key] = dict(folder=name, epochs=history, real=n, synthetic=0, covered=int(seen.sum()))
        yield name, schedules[key]
