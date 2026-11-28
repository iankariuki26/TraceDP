"""Exact check of the read-padding guarantee. Run from TraceDP:

    python3 -m privacy.check_padding

The padding in dp.py claims (eps_trace, delta)-DP for the observed read count
when two neighbouring databases' exact read counts differ by at most k pages.
This script does not sample. It writes down the exact probability of every
possible padding amount, then computes the smallest delta for which
    P[output | D] <= e^eps * P[output | D'] + delta
holds over all sets of outputs, in both directions, for every difference
d = 0..k. The claim is correct if that needed delta never exceeds the claimed one.

It also reports the exact eps when the difference is larger than k, which is
what a shared cache can cause.
"""

from __future__ import annotations

import math

from privacy import dp


def pad_pmf(k: int, eps: float, delta: float) -> list[float]:
    """Exact distribution of dp.padding(): pad = round(S + clamp(Laplace(b), -S, S)),
    with b = k/eps and S = dp.pad_shift(k, eps, delta). Entry j is P[pad = j]."""
    b = k / eps
    S = dp.pad_shift(k, eps, delta)

    def below(x):                       # P[Laplace < x]
        return 0.5 * math.exp(x / b) if x < 0 else 1 - 0.5 * math.exp(-x / b)

    def above(x):                       # P[Laplace >= x]
        return 1 - 0.5 * math.exp(x / b) if x < 0 else 0.5 * math.exp(-x / b)

    p = [0.0] * (2 * S + 1)
    p[0] = below(-S + 0.5)              # everything clamped or rounded down to 0
    p[2 * S] = above(S - 0.5)           # everything clamped or rounded up to 2S
    for j in range(1, 2 * S):
        lo, hi = j - S - 0.5, j - S + 0.5
        if hi <= 0:
            p[j] = 0.5 * (math.exp(hi / b) - math.exp(lo / b))
        elif lo >= 0:
            p[j] = 0.5 * (math.exp(-lo / b) - math.exp(-hi / b))
        else:
            p[j] = 1 - 0.5 * math.exp(lo / b) - 0.5 * math.exp(-hi / b)
    return p


def needed_delta(p: list[float], d: int, eps: float) -> float:
    """Smallest delta that makes the two output distributions (eps, delta)-close
    when the exact read counts differ by d pages. Worst of both directions."""
    n, e = len(p), math.exp(eps)
    one_way = other_way = 0.0
    for o in range(-abs(d), n + abs(d)):
        P = p[o] if 0 <= o < n else 0.0            # database with exact count c
        Q = p[o + d] if 0 <= o + d < n else 0.0    # neighbour with exact count c - d
        one_way += max(0.0, P - e * Q)
        other_way += max(0.0, Q - e * P)
    return max(one_way, other_way)


def exact_eps(p: list[float], d: int, delta: float) -> float:
    """Smallest eps for which a difference of d pages needs no more than delta."""
    lo, hi = 0.0, 50.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if needed_delta(p, d, mid) <= delta:
            hi = mid
        else:
            lo = mid
    return hi


def claim_holds(k: int, eps: float, delta: float) -> tuple[bool, int, float]:
    """(holds?, worst difference, delta needed there) over every d = 0..k."""
    p = pad_pmf(k, eps, delta)
    worst = max(range(k + 1), key=lambda d: needed_delta(p, d, eps))
    need = needed_delta(p, worst, eps)
    return need <= delta, worst, need


def main():
    print("delta actually needed at the claimed eps, worst case over every difference d = 0..k")
    print(f"{'k':>3} {'eps':>5} {'claimed delta':>14} {'avg padding':>12} {'worst d':>8} {'needed delta':>13} {'holds':>6}")
    ok_all = True
    for k, eps, delta in [(25, 1.0, 1e-6), (25, 1.0, 1e-3), (25, 0.5, 1e-6), (25, 2.0, 1e-6),
                          (25, 0.1, 1e-6), (5, 1.0, 1e-6), (50, 1.0, 1e-6), (1, 1.0, 1e-6)]:
        ok, worst, need = claim_holds(k, eps, delta)
        ok_all &= ok
        print(f"{k:>3} {eps:>5} {delta:>14.1e} {dp.pad_shift(k, eps, delta):>12} {worst:>8} {need:>13.3e} {str(ok):>6}")
    print("claim holds in every setting tested:", ok_all)

    k, eps, delta = 25, 1.0, 1e-6
    p = pad_pmf(k, eps, delta)
    print(f"\nexact eps when the read counts differ by d pages (k = {k}, padding sized for eps = {eps}):")
    for d in (21, 24, 25, 28, 29, 30, 31):
        note = "within the bound" if d <= k else "ABOVE the bound: the claimed eps no longer holds"
        print(f"  d = {d:>2}:  eps = {exact_eps(p, d, delta):.3f}   {note}")
    raise SystemExit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
