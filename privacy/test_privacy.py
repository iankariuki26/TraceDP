"""Sanity checks for the experiment code. Run from the TraceDP folder:

    python3 -m privacy.test_privacy

Each check is a control: a case where the right answer is known in advance.
"""

from __future__ import annotations

import math
import random
import shutil
import tempfile

from privacy import dp
from privacy.auditor import audit, clopper_pearson
from privacy.engine import Engine, Config
from privacy.workload import make_rows, load, make_neighbour, rarest_song_targets

PASSED = 0


def check(name, cond, detail=""):
    global PASSED
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
    if not cond:
        raise SystemExit(1)
    PASSED += 1


def main():
    rng = random.Random(0)

    print("auditor")
    lo, hi = clopper_pearson(0, 100, 0.05)
    check("0 of 100 gives upper limit 1 - 0.025^(1/100)", lo == 0.0 and abs(hi - (1 - 0.025 ** 0.01)) < 1e-6)
    lo, hi = clopper_pearson(50, 100, 0.05)
    check("50 of 100 gives about [0.398, 0.602]", abs(lo - 0.3983) < 2e-3 and abs(hi - 0.6017) < 2e-3)
    same_a = [rng.gauss(0, 1) for _ in range(2000)]
    same_b = [rng.gauss(0, 1) for _ in range(2000)]
    r = audit(same_a, same_b, random.Random(1))
    check("identical distributions audit to about zero", r["eps_lower"] < 0.25, f"eps_lower={r['eps_lower']:.3f}")
    lap_a = [1 + dp.laplace(rng, 1.0) for _ in range(4000)]     # sensitivity 1, eps 1
    lap_b = [0 + dp.laplace(rng, 1.0) for _ in range(4000)]
    r = audit(lap_a, lap_b, random.Random(2))
    check("a true eps=1 mechanism audits to at most 1, and above 0.3",
          0.3 < r["eps_lower"] <= 1.0, f"eps_lower={r['eps_lower']:.3f}")
    r = audit([5] * 1000, [4] * 1000, random.Random(3))
    check("perfectly separable scores hit the trial-count ceiling",
          abs(r["eps_lower"] - math.log((0.025 ** (1 / 500)) / (1 - 0.025 ** (1 / 500)))) < 1e-3,
          f"eps_lower={r['eps_lower']:.2f}")

    print("padding")
    shift = dp.pad_shift(5, 1.0, 1e-6)
    pads = [dp.padding(5, 1.0, 1e-6, rng) for _ in range(20000)]
    check("padding is never negative and never above 2*shift", min(pads) >= 0 and max(pads) <= 2 * shift)
    check("padding averages the shift", abs(sum(pads) / len(pads) - shift) < 0.5, f"shift={shift}")
    from privacy.check_padding import claim_holds, pad_pmf, exact_eps
    for kk, ee, dd in ((25, 1.0, 1e-6), (5, 1.0, 1e-6), (25, 0.5, 1e-3)):
        ok, worst, need = claim_holds(kk, ee, dd)
        check(f"exact: padding is (eps={ee}, delta={dd:g})-DP for every difference up to k={kk}",
              ok, f"needs delta={need:.2e} at d={worst}")
    over = exact_eps(pad_pmf(25, 1.0, 1e-6), 31, 1e-6)
    check("exact: a 31-page difference under k=25 padding gives eps 1.24, above the claim",
          abs(over - 1.24) < 0.005, f"eps={over:.3f}")

    print("engine (seed 1, same data as the H1 probe)")
    rows = make_rows(1)
    song, target = rarest_song_targets(rows, 1)[0]
    base = tempfile.mkdtemp()
    try:
        d, d_inplace, d_reload = base + "/D", base + "/Dp_inplace", base + "/Dp_reload"
        load(d, rows)
        make_neighbour(d, d_inplace, rows, target, "in_place")
        make_neighbour(d, d_reload, rows, target, "reload")
        eD, eI, eR = Engine(d), Engine(d_inplace), Engine(d_reload)
        plain = Config(cache="cold", answer_noise=False)
        oD, oI, oR = (e.count(song, plain, rng) for e in (eD, eI, eR))
        check("reproduces the H1 probe row (292, 52, 18, 17, 19, 18)",
              (song, target, oD.true_count, oR.true_count, oD.observed_reads, oR.observed_reads) == (292, 52, 18, 17, 19, 18))
        check("in-place removal: one row gone, at most one page fewer",
              oI.true_count == 17 and 0 <= oD.observed_reads - oI.observed_reads <= 1,
              f"reads {oD.observed_reads} vs {oI.observed_reads}")
        full = Config(scan="full", cache="cold", answer_noise=False)
        fD, fI = eD.count(song, full, rng), eI.count(song, full, rng)
        check("clean case: a full scan reads the same pages with or without the user",
              fD.observed_reads == fI.observed_reads == eD.n_blocks and fD.true_count == 18 and fI.true_count == 17,
              f"{fD.observed_reads} pages")
        padded = Config(cache="cold", pad=True, k=25)
        o = eD.count(song, padded, rng)
        check("observed reads = true reads + padding", o.observed_reads == o.true_reads + o.pad and o.true_reads == 19)
        shared = Config(cache="shared", answer_noise=False)
        eD.cold()
        first, again = eD.count(song, shared, rng), eD.count(song, shared, rng)
        check("shared cache: repeating a query reads nothing new", first.observed_reads == 19 and again.observed_reads == 0)
        for e in (eD, eI, eR):
            e.close()
    finally:
        shutil.rmtree(base)
    print(f"\n{PASSED} checks passed")


if __name__ == "__main__":
    main()
