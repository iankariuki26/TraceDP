"""The two noise mechanisms.

1. Answer noise: Laplace noise on a COUNT.
     privacy unit : one user (all of their rows, at most k)
     sensitivity  : k   (removing one user changes a count by at most k)
     guarantee    : eps_answer-DP per released answer

2. Read padding: extra dummy page reads, so the observed read count is
       true reads + pad,   pad = shift + clamp(Laplace(k / eps_trace), -shift, +shift)
     pad is never negative, because reads can be added but not removed.
     released output : the number of physical page reads of one query
     adjacency       : one user removed in place (other rows do not move)
     sensitivity     : k pages, ASSUMING the query starts on a cold cache and
                       reads each page at most once. A shared cache can break
                       this assumption; that is what the cross-query test measures.
     guarantee       : (eps_trace, delta)-DP per query under that assumption,
                       with shift = k + (k / eps_trace) * ln(1 / delta).
     accounting      : basic composition (budgets add up across queries, and
                       eps_answer + eps_trace for one query's answer and reads).

   Why the guarantee holds. Take two exact read counts that differ by d <= k.
     - For an output both databases can produce away from the two ends, the
       probabilities are Laplace interval probabilities shifted by d, so their
       ratio is at most e^(d * eps_trace / k) <= e^eps_trace.
     - What is left is the outputs only one database can produce, plus the two
       end points where clamped probability piles up. Their total probability is
       at most delta, because shift - k >= (k / eps_trace) * ln(1 / delta).
   privacy/check_padding.py verifies this exactly (no sampling) for every d = 0..k
   and several settings. The argument has not been reviewed by anyone else.
"""

from __future__ import annotations

import math


def laplace(rng, scale: float) -> float:
    u = rng.random() - 0.5
    return -scale * math.copysign(1.0, u) * math.log(1 - 2 * abs(u))


def noisy_count(true_count: int, k: int, eps_answer: float, rng) -> float:
    return true_count + laplace(rng, k / eps_answer)


def pad_shift(k: int, eps_trace: float, delta: float) -> int:
    return math.ceil(k + (k / eps_trace) * math.log(1 / delta))


def padding(k: int, eps_trace: float, delta: float, rng) -> int:
    """How many dummy reads to add to one query. Always between 0 and 2*shift."""
    shift = pad_shift(k, eps_trace, delta)
    noise = max(-shift, min(shift, laplace(rng, k / eps_trace)))
    return int(round(shift + noise))
