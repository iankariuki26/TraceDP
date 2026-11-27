"""The auditor: turns "how well can two databases be told apart" into a lower
bound on the privacy loss epsilon.

Idea. If a mechanism is (eps, delta)-DP, then for ANY event E about what the
observer sees,   P[E | D] <= e^eps * P[E | D'] + delta   (and the same with D
and D' swapped). So if we find an event that is common under one database and
rare under the other, the mechanism's true eps must be at least
        ln( (P[E | one] - delta) / P[E | other] ).
We estimate both probabilities from repeated runs, and use exact binomial
(Clopper-Pearson) confidence limits so the bound holds with high confidence.

To avoid fooling ourselves, the event is chosen on one half of the runs
(calibration) and scored on the other half (test).
"""

from __future__ import annotations

import bisect
import math


def _binom_cdf(x: int, n: int, p: float) -> float:
    """P[Binomial(n, p) <= x], computed in log space."""
    if x < 0:
        return 0.0
    if x >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    lp, lq = math.log(p), math.log1p(-p)
    total = 0.0
    for i in range(x + 1):
        total += math.exp(math.lgamma(n + 1) - math.lgamma(i + 1)
                          - math.lgamma(n - i + 1) + i * lp + (n - i) * lq)
    return min(1.0, total)


def clopper_pearson(x: int, n: int, alpha: float) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) confidence interval for a proportion, x of n."""
    def solve(target_fn):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if target_fn(mid):
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2
    # lower: largest p with P[X >= x | p] <= alpha/2
    lower = 0.0 if x == 0 else solve(lambda p: 1 - _binom_cdf(x - 1, n, p) <= alpha / 2)
    # upper: smallest p with P[X <= x | p] <= alpha/2
    upper = 1.0 if x == n else solve(lambda p: _binom_cdf(x, n, p) > alpha / 2)
    return lower, upper


def _wilson(x: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Quick approximate confidence limits for a proportion (used only to pick
    the event during calibration; the reported bound uses the exact limits)."""
    p = x / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def _rate(sorted_scores, t, side: str) -> int:
    """How many scores are >= t (side 'ge') or <= t (side 'le')."""
    if side == "ge":
        return len(sorted_scores) - bisect.bisect_left(sorted_scores, t)
    return bisect.bisect_right(sorted_scores, t)


def audit(scores_d, scores_dp, rng, alpha: float = 0.05, delta: float = 0.0) -> dict:
    """Lower-bound eps from two samples of an observer's score.

    scores_d  : the score (e.g. observed page reads) over repeated runs on D
    scores_dp : the same over repeated runs on D'
    Returns the bound and the event that produced it.
    """
    a, b = list(scores_d), list(scores_dp)
    rng.shuffle(a)
    rng.shuffle(b)
    half_a, half_b = len(a) // 2, len(b) // 2
    cal = {"D": sorted(a[:half_a]), "Dp": sorted(b[:half_b])}
    test = {"D": sorted(a[half_a:]), "Dp": sorted(b[half_b:])}

    # 1. Calibration: pick the event (threshold, side, which database is "common").
    #    Each candidate is ranked by a deliberately cautious estimate of the
    #    bound it would give (wide Wilson limits, z = 4). Hundreds of candidates
    #    are compared, and without this caution a rare tail event that looks
    #    good by luck wins here and then scores badly on the test half.
    best = None
    thresholds = sorted(set(cal["D"]) | set(cal["Dp"]))
    if len(thresholds) > 200:                      # continuous scores: use a grid
        step = len(thresholds) / 200
        thresholds = [thresholds[int(i * step)] for i in range(200)]
    for t in thresholds:
        for side in ("ge", "le"):
            for num, den in (("D", "Dp"), ("Dp", "D")):
                p_num_lo, _ = _wilson(_rate(cal[num], t, side), len(cal[num]), z=4.0)
                _, p_den_hi = _wilson(_rate(cal[den], t, side), len(cal[den]), z=4.0)
                if p_num_lo - delta <= 0:
                    continue
                est = math.log((p_num_lo - delta) / p_den_hi)
                if best is None or est > best[0]:
                    best = (est, t, side, num, den)
    if best is None:
        return {"eps_lower": 0.0, "event": None, "n_test": len(test["D"])}
    _, t, side, num, den = best

    # 2. Test: score that one event on held-out runs, with exact confidence limits.
    x_num, n_num = _rate(test[num], t, side), len(test[num])
    x_den, n_den = _rate(test[den], t, side), len(test[den])
    p_num_lo, _ = clopper_pearson(x_num, n_num, alpha)      # each side at alpha/2
    _, p_den_hi = clopper_pearson(x_den, n_den, alpha)
    eps = 0.0
    if p_num_lo - delta > 0 and p_den_hi > 0:
        eps = max(0.0, math.log((p_num_lo - delta) / p_den_hi))
    return {
        "eps_lower": eps,
        "event": f"score {'>=' if side == 'ge' else '<='} {t}, more likely under {num}",
        "rate_common": x_num / n_num, "rate_rare": x_den / n_den,
        "n_test": n_num,
    }
