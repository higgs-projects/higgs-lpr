"""Number-balanced repeats, per-province quotas and rotation across epochs."""

from collections import Counter, defaultdict

import numpy as np

from training import PROVINCES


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
