"""Paired sampling with a full-pool coverage guarantee and common training budgets."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from training import PROVINCES, file_sha256
from training.artifacts import read, verify, write_json
from training.recipes.sampling import epoch_order, plan_orders


def index_data(cache, previous):
    """Use exactly the old CNN pool, including the split that was dev only for SpatialAttention."""
    n = previous["sampling"]["real"]
    verify(cache / "index.npz", read(cache / "split.json")["index_sha256"])
    verify(cache / "quality.npz", read(cache / "cache.json")["hashes"]["quality.npz"])
    with np.load(cache / "index.npz", allow_pickle=False) as d:
        split, numbers, sources = d["split"], d["numbers"], d["sources"]
    if (
        not np.isin(split[:n], ("train", "dev")).all()
        or not (split[n:] == "val").all()
        or Counter(sources[:n]) != Counter(previous["sampling"]["sources"])
        or set(numbers[:n]).intersection(numbers[n:])
    ):
        raise ValueError("Mixed-01 training and validation splits changed")
    with np.load(cache / "quality.npz", allow_pickle=False) as d:
        quality = sum(d[k][:n].astype(np.int32) << i for i, k in enumerate(sorted(d.files)))
    return numbers, sources[:n], quality


def adjustable(order, seen):
    """Protect the first visit to every training row even in a capped province."""
    free = np.ones(len(order), dtype=bool)
    unique, first = np.unique(order, return_index=True)
    free[first[~seen[unique]]] = False
    seen[unique] = True
    return free


class Sampler:
    def __init__(self, numbers, sources, quality, characters, cap):
        labels, self.ids = np.unique(numbers, return_inverse=True)
        self.cap = cap
        self.characters = list(characters)
        self.special = np.array([any(c in n for c in self.characters) for n in labels])[self.ids]
        self.prefix = np.array([n[0] for n in numbers])
        self.source_names, self.source = np.unique(sources, return_inverse=True)
        self.quality = quality
        self.pools = {}
        for p in np.unique(self.prefix):
            rows = np.flatnonzero(self.prefix == p)
            strata = self.source[rows] * (quality.max() + 1) + quality[rows]
            w = 1 / np.sqrt(np.bincount(strata)[strata])
            self.pools[p] = (rows, w / w.sum())

    def adjust(self, base, free, rng, *, fraction=None):
        """Replace only eligible visits within each province, never add training steps."""
        order = base.copy()
        prefix = self.prefix[base]
        counts = np.bincount(self.ids[base], minlength=self.ids.max() + 1)
        for p, (rows, weights) in self.pools.items():
            eligible = free & (prefix == p)
            if fraction is None:
                # At most one extra view of each distinct special plate in this epoch.
                slots = np.flatnonzero(eligible & ~self.special[base])
                candidates = rng.permutation(rows[self.special[rows]])
                _, indices = np.unique(self.ids[candidates], return_index=True)
                candidates = rng.permutation(candidates[indices])
                candidates = candidates[counts[self.ids[candidates]] < self.cap + 1]
                slots = rng.permutation(slots)[: len(candidates)]
                order[slots] = candidates[: len(slots)]
            else:
                slots = np.flatnonzero(eligible & (rng.random(len(base)) < fraction))
                candidates = rng.choice(rows, len(slots), p=weights)
                # Reserve capacity against the original batch of visits. Reject excess repeats.
                for pos, candidate in zip(slots, candidates, strict=True):
                    key = self.ids[candidate]
                    if counts[key] < self.cap + 1:
                        order[pos] = candidate
                        counts[key] += 1
        if not np.array_equal(self.prefix[order], prefix) or not np.array_equal(order[~free], base[~free]):
            raise ValueError("Unpaired resampling")
        return order

    def describe(self, order):
        prefixes, counts = np.unique(self.prefix[order], return_counts=True)
        return dict(
            draws=len(order),
            prefixes={str(k): int(v) for k, v in zip(prefixes, counts, strict=True)},
            special=int(self.special[order].sum()),
            sources=dict(
                zip(
                    self.source_names.tolist(),
                    np.bincount(self.source[order], minlength=len(self.source_names)).tolist(),
                    strict=True,
                )
            ),
            quality_flagged=int(np.count_nonzero(self.quality[order])),
        )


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
    protected = {}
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
                ids = orders[cap]
                fraction = recipe.get("scene", {}).get("fraction")
                # A distinct random stream per operation, independent of arm names or execution order.
                steps = []
                if fraction is not None:
                    steps.append((1, fraction))
                if "special" in recipe:
                    steps.append((3 if fraction is not None else 2, None))
                for stream, mix in steps:
                    key = (cap, fraction, stream)
                    if key not in adjusted:
                        if key not in protected:
                            protected[key] = np.zeros(n, dtype=bool)
                        free = adjustable(ids, protected[key])
                        rng = np.random.default_rng([seed, epoch, stream])
                        adjusted[key] = sampler.adjust(ids, free, rng, fraction=mix)
                    ids = adjusted[key]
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
