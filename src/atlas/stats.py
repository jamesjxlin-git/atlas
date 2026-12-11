"""Confidence intervals for evaluation metrics.

Binary metrics (Hit@K, abstention) use the Wilson score interval, which stays
well-behaved at small n and at 0% or 100%. Continuous metrics (MRR, NDCG,
faithfulness) use a seeded percentile bootstrap so reruns give identical
intervals.
"""

from __future__ import annotations

import math
import random
from statistics import mean
from typing import Iterable

Z_95 = 1.959963984540054


def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    if n <= 0:
        raise ValueError("n must be positive.")
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n.")
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def bootstrap_interval(values: list[float], *, resamples: int = 2000, alpha: float = 0.05,
                       seed: int = 0) -> tuple[float, float]:
    if not values:
        raise ValueError("values must be nonempty.")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(mean(rng.choices(values, k=n)) for _ in range(resamples))
    low = means[int(math.floor(alpha / 2 * (resamples - 1)))]
    high = means[int(math.ceil((1 - alpha / 2) * (resamples - 1)))]
    return low, high


def summarize(values: Iterable[float | int | None], *, seed: int = 0) -> dict | None:
    """Mean with a 95% interval; None values (unknown) are excluded and counted."""
    values = list(values)
    known = [float(v) for v in values if v is not None]
    if not known:
        return None
    binary = all(v in (0.0, 1.0) for v in known)
    if binary:
        low, high = wilson_interval(int(sum(known)), len(known))
        method = "wilson"
    else:
        low, high = bootstrap_interval(known, seed=seed)
        method = "bootstrap"
    return {"mean": mean(known), "ci95": [round(low, 4), round(high, 4)], "n": len(known),
            "excluded_unknown": len(values) - len(known), "method": method}
