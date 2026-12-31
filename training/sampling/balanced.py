"""Two-stage OCR sampling. Plans include the CutMix partner so workers need no pairing RNG."""

from collections import Counter, defaultdict
from typing import NamedTuple

import numpy as np

from training import PROVINCES, file_sha256
from training.data.manifest import number_id, subset_key


class Stratum(NamedTuple):
    group: str
    double: bool
    pair_key: tuple | None
    color: str | None = None


def stratum(row, plate):
    # CRPD's "double" subset counts vehicles/plates in the scene, not rows on one plate.
    number = plate["number"]
    kind = plate.get("plate_type")
    double = bool(plate.get("double_row")) or kind == "双层黄牌"
    color = plate.get("color")
    key = None
    if not double and number[:1] in PROVINCES and len(number) in (7, 8) and number[1:].isascii():
        if not kind:
            if len(number) == 7:
                kind = {"蓝": "普通蓝牌", "黄": "单层黄牌", "黑": "黑色车牌"}.get(color)
                if not color and row.get("source") == "ccpd2019":
                    kind = "普通蓝牌"
            elif color == "绿" or row.get("source") == "ccpd2020":
                if number[2] in "DF":
                    kind = "新能源小型车"
                elif number[-1] in "DF":
                    kind = "新能源大型车"
        if kind:
            key = (kind, len(number))
    return Stratum(subset_key(row), double, key, color)


def weights(numbers, strata, group_alpha, rare_alpha, boost):
    groups = Counter(s.group for s in strata)
    chars = Counter(c for n in numbers for c in n)
    return np.array(
        [
            groups[s.group] ** -group_alpha
            * min(map(chars.get, n)) ** -rare_alpha
            * (boost if s.double else 1)
            for n, s in zip(numbers, strata, strict=True)
        ]
    )


def pair_indices(rng, order, numbers, strata, partners, probability, reserved, color_ids):
    paired = np.full(len(order), -1, dtype="<i8")
    for pos in np.flatnonzero(rng.random(len(order)) < probability):
        i = order[pos]
        group = partners.get(strata[i].pair_key)
        if not group or len(group) < 2:
            continue
        j = group[rng.integers(len(group))]
        if i == j:
            continue
        mixed = numbers[i][0] + numbers[j][1:]
        # New combinations must not recreate an evaluation plate, even across dataset boundaries.
        if mixed not in (numbers[i], numbers[j]) and (mixed in reserved or number_id(mixed) in color_ids):
            continue
        paired[pos] = j
    return paired


def balanced_photos(rng, numbers, weights, quota, supplement, config):
    """Reserve one slot per OpenITS image. Limit draws per full number across all other real images."""
    main = len(numbers) - supplement
    remaining = quota - supplement
    unique, ids = np.unique(numbers[:main], return_inverse=True)
    cap = config["max_per_number"]
    if not 0 <= remaining <= cap * len(unique):
        raise ValueError("Real quota incompatible with OpenITS size and max_per_number")
    support = Counter(n[0] for n in unique)
    # Average over frames of the same number before weighting by distinct prefix support.
    factors = np.array([support[n[0]] ** -config["province_alpha"] for n in unique])
    p = weights[:main] / np.bincount(ids)[ids] * factors[ids]
    slots = np.full(len(unique), cap)
    order = []
    while remaining:
        p[slots[ids] == 0] = 0
        for i in rng.choice(main, remaining, p=p / p.sum()):
            if slots[ids[i]]:
                slots[ids[i]] -= 1
                order.append(i)
                remaining -= 1
    return np.concatenate((np.asarray(order, dtype="<i8"), np.arange(main, len(numbers))))


def plan_balanced(
    numbers, real, strata, recipe, seed, epochs, total_epochs, folder, reserved, color_ids, *, supplement=0
):
    stages = recipe["stages"]
    mix = recipe.get("province_cutmix")
    cutoff = round(total_epochs * stages["first_ratio"])
    quota = recipe["synthetic"]["samples_per_epoch"]
    main = real - supplement
    partners = defaultdict(list)
    if mix:
        for i, item in enumerate(strata):
            if item.pair_key:
                partners[item.pair_key].append(i)
    folder.mkdir()
    previous = None
    joint = None
    if "province_color" in recipe:
        from .joint import joint_weights

        joint = joint_weights(numbers, strata, real, recipe["province_color"]["alpha"])
    for epoch in epochs:
        stage = 1 if epoch <= cutoff else 2
        if stage != previous:
            group = stages["first_group_alpha" if stage == 1 else "second_group_alpha"]
            rare = 0 if stage == 1 else stages["rare_alpha"]
            w = weights(numbers, strata, group, rare, stages["double_row_boost"])
            if joint is not None:
                w *= joint
            if not supplement:
                w[:main] /= w[:main].sum()
            w[real:] /= w[real:].sum()
            previous = stage
        rng = np.random.default_rng([seed, epoch])
        if supplement:
            photos = balanced_photos(rng, numbers[:real], w, quota, supplement, recipe["openits"])
        else:
            photos = rng.choice(main, quota, p=w[:main])
        generated = real + rng.choice(len(numbers) - real, quota, p=w[real:])
        order = np.concatenate((photos, generated)).astype("<i8")
        rng.shuffle(order)
        groups = Counter(strata[i].group for i in order)
        prefixes = Counter(numbers[i][0] for i in order)
        pairs = 0
        if mix and stage == 2 and epoch <= total_epochs - mix["close_last_epochs"]:
            paired = pair_indices(
                rng, order, numbers, strata, partners, mix["probability"], reserved, color_ids
            )
            pairs = int(np.count_nonzero(paired >= 0))
            order = np.column_stack((order, paired))
        file = folder / f"{epoch}.npy"
        np.save(file, order, allow_pickle=False)
        yield dict(
            epoch=epoch,
            stage=stage,
            draws=len(order),
            real_draws=quota,
            synthetic_draws=quota,
            groups=groups,
            prefixes=prefixes,
            cutmix=pairs,
            sha256=file_sha256(file),
        )
