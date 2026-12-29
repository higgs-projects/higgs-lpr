"""Resample by source and quality within each province, preserving first visits."""

import numpy as np

from .special import replace_special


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
        self.special = np.array([any(c in n for c in characters) for n in labels])[self.ids]
        self.prefix = np.array([n[0] for n in numbers])
        self.source_names, self.source = np.unique(sources, return_inverse=True)
        self.quality = quality
        self.protected = {}
        self.pools = {}
        quality_bins = int(quality.max()) + 1
        for p in np.unique(self.prefix):
            rows = np.flatnonzero(self.prefix == p)
            strata = self.source[rows] * quality_bins + quality[rows]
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
                replace_special(order, eligible, rows, self.special, self.ids, counts, self.cap, rng)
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

    def apply(self, ids, recipe, seed, epoch, *, cache=None):
        """Use identical streams for standalone and paired plans, independent of arm order."""
        cap = recipe["sampling"].get("max_province_share", 1)
        fraction = recipe.get("scene", {}).get("fraction")
        steps = []
        if fraction is not None:
            steps.append((1, fraction))
        if "special" in recipe:
            steps.append((3 if fraction is not None else 2, None))
        for stream, mix in steps:
            key = (cap, fraction, stream)
            if cache is not None and key in cache:
                ids = cache[key]
                continue
            if key not in self.protected:
                self.protected[key] = np.zeros(len(self.ids), dtype=bool)
            free = adjustable(ids, self.protected[key])
            rng = np.random.default_rng([seed, epoch, stream])
            ids = self.adjust(ids, free, rng, fraction=mix)
            if cache is not None:
                cache[key] = ids
        return ids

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
