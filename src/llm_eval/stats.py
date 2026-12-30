"""Small-sample statistics for eval results: confidence intervals and paired tests.

Eval suites are often tens of cases, where a few flipped answers move accuracy
by several points. These helpers say how much of a number is noise.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

Z_95 = 1.959963984540054


def wilson_interval(passed: int, total: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% by default).

    Unlike the normal approximation it stays inside [0, 1] and is sensible at
    0% and 100% accuracy, which small suites hit often.
    """
    if total <= 0:
        return 0.0, 1.0
    if not 0 <= passed <= total:
        raise ValueError(f"passed must be between 0 and {total}, got {passed}")
    p = passed / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    low = 0.0 if passed == 0 else max(0.0, centre - half)
    high = 1.0 if passed == total else min(1.0, centre + half)
    return low, high


def mcnemar_exact(regressed: int, fixed: int) -> float:
    """Two-sided exact McNemar p-value for paired pass/fail outcomes.

    Only discordant cases count: ``regressed`` passed before and fail now,
    ``fixed`` the reverse. Under "no real change" each flip is a fair coin,
    so the p-value is a two-sided binomial test of ``min(b, c)`` out of
    ``b + c`` at p = 0.5.
    """
    if regressed < 0 or fixed < 0:
        raise ValueError("counts must be non-negative")
    n = regressed + fixed
    if n == 0:
        return 1.0
    k = min(regressed, fixed)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_bootstrap_delta(
    pairs: Sequence[tuple[bool, bool]],
    *,
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for ``head accuracy - base accuracy`` over paired cases.

    ``pairs`` holds one ``(base_passed, head_passed)`` per case present in both
    runs. Cases are resampled with replacement, keeping each pair together, so
    the interval reflects that both runs saw the same questions. A fixed seed
    makes reports reproducible.
    """
    if not pairs:
        return 0.0, 0.0
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    diffs = [int(h) - int(b) for b, h in pairs]
    if all(d == diffs[0] for d in diffs):
        return float(diffs[0]), float(diffs[0])
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(resamples))
    tail = (1 - confidence) / 2
    low = means[int(math.floor(tail * (resamples - 1)))]
    high = means[int(math.ceil((1 - tail) * (resamples - 1)))]
    return low, high
