"""Audited epsilon for each setup, on the hardest case found. Run from TraceDP,
after run_cross_query with --canary:

    python3 -m privacy.run_audit --seed 1 --frames 64

For one cache size it takes the cross-query results, picks the (target,
warm-up) pair with the largest read-count difference, rebuilds those two
databases, re-measures every setup with the real engine, and then audits each
setup: many simulated runs of "exact read count + fresh padding noise" on D
and on D', scored by privacy/auditor.py.

Why simulate the noise: for a fixed database and query sequence the exact read
count never varies (the cross-query run shows this), so the only randomness in
what the observer sees is the padding. The script checks that against real
padded runs before auditing.

The pair is chosen from exact counts, before any noise is drawn, so choosing
it does not bias the confidence level of the audit.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import tempfile

from privacy import dp
from privacy.auditor import audit
from privacy.engine import Engine, Config
from privacy.workload import make_rows, load, make_neighbour, rarest_song_targets, with_canary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--eps-trace", type=float, default=1.0)
    ap.add_argument("--delta", type=float, default=1e-6)
    ap.add_argument("--eps-answer", type=float, default=0.5)
    ap.add_argument("--trials", type=int, default=40000, help="simulated runs per database")
    ap.add_argument("--users", type=int, default=2000)
    ap.add_argument("--songs", type=int, default=300)
    ap.add_argument("--plays", type=int, default=25)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    k = args.plays

    size = "" if (args.users, args.songs, k) == (2000, 300, 25) else f"_u{args.users}_s{args.songs}_k{k}"
    src = os.path.join(args.out, f"cross_query_seed{args.seed}_in_place_canary{size}.csv")
    rows_csv = [r for r in csv.DictReader(open(src)) if int(r["frames"]) == args.frames]
    worst = max(rows_csv, key=lambda r: abs(int(r["probe_D"]) - int(r["probe_Dp"])))
    probe, target, warm = int(worst["probe_song"]), int(worst["target"]), int(worst["warm_song"])

    base_rows = make_rows(args.seed, args.users, args.songs, k)
    i = [s for s, _ in rarest_song_targets(base_rows, len(base_rows))].index(probe)
    rows = with_canary(base_rows, probe, target, k, args.seed * 1000 + i)
    rng = random.Random(args.seed + 99)
    exact = Config(answer_noise=False)
    tmp = tempfile.mkdtemp()
    try:
        d_dir, dp_dir = tmp + "/D", tmp + "/Dp"
        load(d_dir, rows)
        make_neighbour(d_dir, dp_dir, rows, target, "in_place")
        m = {}
        for name, path in (("D", d_dir), ("Dp", dp_dir)):
            e = Engine(path, args.frames)
            e.cold(); cold = e.count(probe, exact, rng)
            e.cold(); e.count(warm, exact, rng); shared = e.count(probe, exact, rng)
            full = e.count(probe, Config(scan="full", cache="cold", answer_noise=False), rng)
            # real padded runs, to confirm observed = exact + padding
            pcfg = Config(cache="cold", pad=True, eps_trace=args.eps_trace, delta_trace=args.delta, k=k)
            real = [e.count(probe, pcfg, rng) for _ in range(20)]
            assert all(o.observed_reads == cold.observed_reads + o.pad for o in real)
            m[name] = dict(count=cold.true_count, cold=cold.observed_reads,
                           shared=shared.observed_reads, full=full.observed_reads)
            e.close()
    finally:
        shutil.rmtree(tmp)
    assert (m["D"]["shared"], m["Dp"]["shared"]) == (int(worst["probe_D"]), int(worst["probe_Dp"])), "does not match the cross-query file"

    n = args.trials
    pad = lambda: dp.padding(k, args.eps_trace, args.delta, rng)
    shift = dp.pad_shift(k, args.eps_trace, args.delta)
    setups = [
        ("answer noise only: the noisy answer", args.eps_answer,
         lambda w: dp.noisy_count(m[w]["count"], k, args.eps_answer, rng), min(n, 4000)),
        ("answer noise only: the read count (no padding)", None, lambda w: m[w]["cold"], min(n, 4000)),
        ("full table scan: the read count", 0.0, lambda w: m[w]["full"], min(n, 4000)),
        ("padded reads, cold cache per query", args.eps_trace, lambda w: m[w]["cold"] + pad(), n),
        ("padded reads, shared cache (after warm-up)", args.eps_trace, lambda w: m[w]["shared"] + pad(), n),
    ]
    print(f"seed {args.seed}, cache {args.frames} pages, k = {k}, probe song {probe}, warm-up song {warm}")
    print(f"exact read counts  D / D':  cold {m['D']['cold']} / {m['Dp']['cold']},  "
          f"after warm-up {m['D']['shared']} / {m['Dp']['shared']},  full scan {m['D']['full']} / {m['Dp']['full']}")
    print(f"padding: eps_trace = {args.eps_trace}, delta = {args.delta}, average {shift} dummy reads per query\n")
    print(f"{'setup':48s} {'claimed eps':>11} {'read diff':>9} {'audited eps (95% lower bound)':>30}")
    results = []
    for name, claimed, draw, trials in setups:
        a = [draw("D") for _ in range(trials)]
        b = [draw("Dp") for _ in range(trials)]
        r = audit(a, b, random.Random(args.seed), alpha=0.05,
                  delta=args.delta if "padded" in name else 0.0)
        diff = "" if "noisy answer" in name else str(
            (m["D"]["shared"] - m["Dp"]["shared"]) if "shared" in name else
            (m["D"]["full"] - m["Dp"]["full"]) if "full" in name else (m["D"]["cold"] - m["Dp"]["cold"]))
        claim = "none" if claimed is None else f"{claimed:g}"
        print(f"{name:48s} {claim:>11} {diff:>9} {r['eps_lower']:>30.3f}")
        results.append(dict(setup=name, claimed_eps=claimed, read_diff=diff, trials_per_db=trials, **r))
    out = os.path.join(args.out, f"audit_seed{args.seed}_frames{args.frames}{size}.json")
    json.dump(dict(seed=args.seed, frames=args.frames, k=k, rows=len(rows), probe_song=probe, warm_song=warm,
                   target=target, exact_reads=m, eps_trace=args.eps_trace, delta=args.delta,
                   avg_padding=shift, results=results), open(out, "w"), indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
