"""Scenario-cluster bootstrap and exact signed-rank statistics for paired costs."""
from collections import defaultdict
from math import sqrt

import numpy as np


def signed_rank(differences):
    values = np.array(differences, dtype=float)
    values = values[~np.isclose(values, 0, atol=1e-10, rtol=0)]
    if not len(values):
        return {"p": 1., "rank_biserial": 0., "nonzero": 0}
    order = np.argsort(abs(values))
    ranks = np.empty(len(values), dtype=int)
    sorted_abs = abs(values[order])
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and np.isclose(sorted_abs[end], sorted_abs[start], atol=1e-10, rtol=0):
            end += 1
        ranks[order[start:end]] = start + 1 + end
        start = end
    total = int(ranks.sum())
    positive = int(ranks[values > 0].sum())
    lower = min(positive, total - positive)
    ways = [0] * (total + 1)
    ways[0] = 1
    allocated = 0
    for rank in ranks:
        for amount in range(allocated, -1, -1):
            ways[amount + rank] += ways[amount]
        allocated += rank
    return {"p": min(1., 2 * sum(ways[:lower + 1]) / 2 ** len(values)),
            "rank_biserial": (2 * positive - total) / total, "nonzero": len(values)}


def paired_summary(pairs, metric):
    groups = defaultdict(list)
    per_seed = defaultdict(list)
    for case, seed, baseline, candidate in pairs:
        difference = baseline[metric] - candidate[metric]
        groups[case].append(difference)
        per_seed[seed].append(difference)
    if not pairs:
        return None
    values = np.asarray([np.mean(group) for group in groups.values()])
    rng = np.random.default_rng(417)
    chosen = rng.integers(len(values), size=(10_000, len(values)))
    samples = values[chosen].mean(axis=1)
    std = values.std(ddof=1) if len(values) > 1 else 0.
    mean = float(values.mean())
    low, high = np.percentile(samples, [2.5, 97.5]).tolist()
    return {"difference": mean, "ci95": [low, high], "effect_dz": mean / float(std) if std else None,
            "wilcoxon": signed_rank(values), "cases": len(values), "pairs": len(pairs),
            "conclusion": ("savings" if low > 0 else "higher consumption or cost" if high < 0
                           else "no significant difference"),
            "per_seed": {str(seed): float(np.mean(vals)) for seed, vals in per_seed.items()},
            "seed_sd": sqrt(float(np.var([np.mean(vals) for vals in per_seed.values()], ddof=1)))
            if len(per_seed) > 1 else None}
