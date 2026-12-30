"""Two-dimensional views of unit-length character features. No JIT or training dependency."""

import numpy as np
from scipy.spatial.distance import cdist

from training import PROVINCES


def fuzzy_graph(x):
    # Exact neighbours, local connectivity 1, smooth kNN and fuzzy union.
    d = cdist(x, x)
    np.fill_diagonal(d, np.inf)
    k = min(15, len(x) - 1)
    neighbours = np.argsort(d, axis=1)[:, :k]
    distances = np.take_along_axis(d, neighbours, axis=1)
    delta = distances - distances[:, :1]
    lo = np.zeros((len(x), 1))
    hi = np.full_like(lo, 10.0)
    for _ in range(32):
        sigma = (lo + hi) / 2
        p = np.exp(-delta / sigma)
        large = p.sum(axis=1, keepdims=True) > np.log2(k)
        hi, lo = np.where(large, sigma, hi), np.where(large, lo, sigma)
    weights = np.zeros_like(d)
    np.put_along_axis(weights, neighbours, p, axis=1)
    return weights + weights.T - weights * weights.T


def umap(x, initial):
    """Small-sample UMAP. PCA initialisation, min_dist=0.1, spread=1, batched SGD."""
    w = fuzzy_graph(x)
    i, j = np.nonzero(w > 0.01)
    weight = w[i, j]
    rng = np.random.default_rng(3912)
    y = initial / (initial.std() + 1e-8) + rng.normal(0, 0.001, initial.shape)
    a, b = 1.57694346, 0.89506088
    for epoch in range(150):
        take = rng.random(len(weight)) < weight
        left, right = i[take], j[take]
        delta = y[left] - y[right]
        d2 = np.maximum((delta**2).sum(1, keepdims=True), 1e-8)
        grad = delta * (-2 * a * b * d2 ** (b - 1) / (1 + a * d2**b))
        # Sample non-neighbours uniformly, updating only the source for repulsion.
        src = np.repeat(left, 5)
        diff = y[src] - y[rng.integers(len(y), size=len(src))]
        dist = (diff**2).sum(1, keepdims=True)
        repel = diff * (2 * b / ((0.001 + dist) * (1 + a * dist**b)))
        step = np.zeros_like(y)
        np.add.at(step, left, grad.clip(-4, 4))
        np.add.at(step, right, -grad.clip(-4, 4))
        np.add.at(step, src, repel.clip(-4, 4))
        y += 0.08 * (1 - epoch / 150) * step.clip(-12, 12)
        y -= y.mean(0)
    return y


def align(truth, predicted):
    """Minimum edits. Preserve empty outputs and group extra characters separately."""
    # Break equal edit costs in favour of province-to-province alignment. Otherwise a
    # missing second character can turn a province substitution into a first-slot deletion.
    unit = len(truth) + len(predicted) + 1

    def substitution(a, b):
        return unit * (a != b) + ((a in PROVINCES) != (b in PROVINCES))

    cost = np.zeros((len(truth) + 1, len(predicted) + 1), dtype=int)
    cost[:, 0] = unit * np.arange(len(truth) + 1)
    cost[0, :] = unit * np.arange(len(predicted) + 1)
    for i, a in enumerate(truth, 1):
        for j, b in enumerate(predicted, 1):
            cost[i, j] = min(
                cost[i - 1, j - 1] + substitution(a, b), cost[i - 1, j] + unit, cost[i, j - 1] + unit
            )
    i, j = len(truth), len(predicted)
    pairs = []
    while i or j:
        if i and j and cost[i, j] == cost[i - 1, j - 1] + substitution(truth[i - 1], predicted[j - 1]):
            pairs.append([i, j - 1])
            i -= 1
            j -= 1
        elif i and cost[i, j] == cost[i - 1, j] + unit:
            pairs.append([i, None])
            i -= 1
        else:
            pairs.append([0, j - 1])
            j -= 1
    return pairs[::-1]


def project(samples):
    groups = {}
    for s in samples:
        s["pairs"] = align(s["truth"], s["predicted"])
        for pos, idx in s["pairs"]:
            if idx is not None:
                groups.setdefault(pos, []).append((s, idx))
    for rows in groups.values():
        x = np.stack([s["features"][idx] for s, idx in rows]).astype("float64")
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        x -= x.mean(axis=0)
        _, singular, axes = np.linalg.svd(x, full_matrices=False)
        if len(singular) < 2 or singular[1] < 1e-10:
            continue
        pca = x @ axes[:2].T
        layout = umap(x, pca) if len(x) >= 5 else None
        for i, (s, idx) in enumerate(rows):
            s["tokens"][idx]["pca"] = pca[i].round(5).tolist()
            if layout is not None:
                s["tokens"][idx]["umap"] = layout[i].round(5).tolist()
    for s in samples:
        del s["features"]
