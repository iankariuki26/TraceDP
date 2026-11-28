"""Cost per query against table size. Run from TraceDP:

    python3 -m privacy.run_cost --sizes 50000 100000 200000 500000 1000000

Compares the pages read from disk by
    a full table scan                 (safe: reads every page every time)
    an index lookup on a cold cache   (leaks: reads only the pages it needs)
    the same lookup with DP padding   (index reads + dummy reads)
The padding's average size depends only on k, eps and delta, so it is the same
at every table size; the full scan grows with the table. This script finds
where they cross. Songs scale with the table so rare songs stay rare.
Writes results/cost_by_table_size.csv.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import shutil
import statistics
import tempfile
import time

from privacy import dp
from privacy.engine import Engine, Config
from privacy.workload import make_rows, load, rows_per_song

FIELDS = ["rows", "pages", "full_scan_reads", "index_reads_rare", "index_reads_median_song",
          "index_reads_top_song", "avg_padding", "padded_rare", "padded_median_song",
          "padded_rare_vs_full_scan"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", type=int, nargs="+", default=[50000, 100000, 200000, 500000, 1000000])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--plays", type=int, default=25, help="plays per user = the cap k")
    ap.add_argument("--eps-trace", type=float, default=1.0)
    ap.add_argument("--delta", type=float, default=1e-6)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    k = args.plays
    shift = dp.pad_shift(k, args.eps_trace, args.delta)
    exact = Config(cache="cold", answer_noise=False)
    rng = random.Random(args.seed)
    out = []
    print(f"k = {k}, eps_trace = {args.eps_trace}, delta = {args.delta}: average padding = {shift} dummy reads per query\n")
    print(f"{'rows':>9} {'pages':>6} {'full scan':>9} | {'index, rare song':>16} {'+ padding':>9} {'vs full scan':>12} | {'index, median song':>18} {'+ padding':>9}")
    for size in args.sizes:
        users, songs = size // k, max(300, 300 * size // 50000)
        rows = make_rows(args.seed, users, songs, k)
        per_song = rows_per_song(rows)
        by_size = sorted(per_song, key=lambda s: per_song[s])
        tmp = tempfile.mkdtemp()
        t0 = time.time()
        try:
            load(tmp, rows)
            e = Engine(tmp, 64)
            full = e.count(by_size[0], Config(scan="full", cache="cold", answer_noise=False), rng).observed_reads
            rare = statistics.mean(e.count(s, exact, rng).observed_reads for s in by_size[:20])
            mid = by_size[len(by_size) // 2]
            median = e.count(mid, exact, rng).observed_reads
            top = e.count(by_size[-1], exact, rng).observed_reads
            pages = e.n_blocks
            e.close()
        finally:
            shutil.rmtree(tmp)
        row = dict(zip(FIELDS, [len(rows), pages, full, round(rare, 1), median, top, shift,
                                round(rare + shift, 1), median + shift, round((rare + shift) / full, 3)]))
        out.append(row)
        print(f"{len(rows):>9} {pages:>6} {full:>9} | {rare:>16.1f} {rare + shift:>9.1f} {(rare + shift) / full:>11.2f}x | "
              f"{median:>18} {median + shift:>9}   ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "cost_by_table_size.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
