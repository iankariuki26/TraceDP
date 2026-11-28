"""Cross-query check on PostgreSQL (the counterpart of privacy/run_cross_query.py).
Run from TraceDP, with the container up (see postgres/run_postgres.sh):

    python3 -m postgres.run_cross_query --seed 1 --targets 10 --buffers 32 64

Question: on an unmodified PostgreSQL, does a warm-up query change how much
the NEXT query's page-read count depends on one user?

Same worst-case targets as the microdb runs: for each of the rarest songs we
add one new user (the canary) whose k plays are all of that song. D holds the
canary. D' is the same table after DELETE of the canary's rows and VACUUM, so
no other row moves. The probe is

    SELECT sum(ms_played) FROM plays WHERE song_id = <probe song>

and we compare its "shared read" count on D and on D' three ways:
    cold    : probe alone, on an empty cache
    shared  : warm-up query first, then the probe, on the same cache
    cleared : warm-up, then the cache is emptied (pg_buffercache_evict_all,
              new in PostgreSQL 18), then the probe
Every measurement starts from a server restart, so D and D' start from the
same cache state. No noise is added: these are exact counts, and they show
how large a difference any padding of the read count would have to cover.

PostgreSQL's cache also holds index and catalog pages, so "a cache of 64
pages" here is not the same thing as 64 data pages in microdb.
Results go to results/pg_cross_query_seed{S}.csv and .json.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time

from postgres import pg
from privacy.workload import make_rows, rarest_song_targets, rows_per_song, with_canary

Q = "SELECT sum(ms_played) FROM {t} WHERE song_id = {s}"
FIELDS = ["seed", "buffers", "probe_song", "target", "target_rows_in_probe",
          "warm_song", "warm_rows", "warm_scan", "probe_scan",
          "cold_D", "cold_Dp", "warm_reads_D", "warm_reads_Dp",
          "probe_D", "probe_Dp", "cleared_D", "cleared_Dp"]


def sequence(buffers: int, table: str, warm: int, probe: int):
    """warm-up, probe, empty the cache, probe again: all in one session,
    starting from an empty cache. Returns (warm-up, probe, probe after clearing)."""
    return pg.measure(buffers, [Q.format(t=table, s=warm), Q.format(t=table, s=probe),
                                pg.EVICT, Q.format(t=table, s=probe)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--targets", type=int, default=10)
    ap.add_argument("--buffers", type=int, nargs="+", default=[32, 64],
                    help="cache sizes to test, in 8 kB pages (PostgreSQL's minimum is 16)")
    ap.add_argument("--warmups", type=int, default=25, help="warm-up songs tried per target")
    ap.add_argument("--plays", type=int, default=25, help="plays per user = the cap k")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    if min(args.buffers) < 16:
        ap.error("PostgreSQL does not start with a cache smaller than 16 pages")

    version = pg.setup()
    print(f"PostgreSQL {version}")
    base = make_rows(args.seed, plays_per_user=args.plays)
    targets = rarest_song_targets(base, args.targets)
    n_users = 1 + max(u for u, _, _ in base)
    out, repeat_checks, repeat_same = [], 0, 0
    t0 = time.time()

    for i, (probe, _) in enumerate(targets):
        canary = n_users + i
        rows3 = with_canary(base, probe, canary, args.plays, args.seed * 1000 + i)
        rows = pg.with_ms(rows3, args.seed)
        per_song = rows_per_song(rows3)
        pg.restart()
        pg.load("d", rows)
        pg.load("dp", rows, remove_user=canary)
        # Same warm-up songs as the microdb run: a repeatable random sample of
        # the songs the canary did not play (it only played the probe song).
        others = [s for s in sorted(per_song) if s != probe]
        warmups = random.Random(args.seed * 1000 + i).sample(others, min(50, len(others)))[:args.warmups]
        for buffers in args.buffers:
            cold_D = pg.measure(buffers, [Q.format(t="d", s=probe)])[0]
            cold_Dp = pg.measure(buffers, [Q.format(t="dp", s=probe)])[0]
            for j, w in enumerate(warmups):
                D = sequence(buffers, "d", w, probe)
                Dp = sequence(buffers, "dp", w, probe)
                if j == 0:                  # run the first pair again: is the count repeatable?
                    again = (sequence(buffers, "d", w, probe), sequence(buffers, "dp", w, probe))
                    repeat_checks += 1
                    repeat_same += ([x["read"] for x in again[0]] == [x["read"] for x in D]
                                    and [x["read"] for x in again[1]] == [x["read"] for x in Dp])
                out.append(dict(zip(FIELDS, [
                    args.seed, buffers, probe, canary, args.plays, w, per_song[w],
                    D[0]["scan"], D[1]["scan"], cold_D["read"], cold_Dp["read"],
                    D[0]["read"], Dp[0]["read"], D[1]["read"], Dp[1]["read"],
                    D[2]["read"], Dp[2]["read"]])))
        print(f"target {i + 1}/{len(targets)} done ({time.time() - t0:.0f}s)", flush=True)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"pg_cross_query_seed{args.seed}.csv")
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(out)

    summary = {"seed": args.seed, "k": args.plays, "targets": len(targets), "rows": len(rows),
               "warmups_per_target": args.warmups, "server": pg.settings(),
               "repeat_checks": repeat_checks, "repeat_identical": repeat_same, "by_buffers": {}}
    print(f"\nk (per-user cap) = {args.plays}.  diff = probe reads on D minus probe reads on D'")
    print(f"{'cache':>6} {'pairs':>6} {'max|cold diff|':>15} {'max|shared diff|':>17} "
          f"{'shared > cold':>14} {'shared > k':>11} {'max|cleared diff|':>18}")
    for buffers in args.buffers:
        rs = [r for r in out if r["buffers"] == buffers]
        cold = [abs(r["cold_D"] - r["cold_Dp"]) for r in rs]
        shared = [abs(r["probe_D"] - r["probe_Dp"]) for r in rs]
        cleared = [abs(r["cleared_D"] - r["cleared_Dp"]) for r in rs]
        hist: dict[int, int] = {}
        for s in shared:
            hist[s] = hist.get(s, 0) + 1
        summary["by_buffers"][buffers] = {
            "pairs": len(rs), "max_cold_diff": max(cold), "max_shared_diff": max(shared),
            "max_cleared_diff": max(cleared),
            "pairs_shared_gt_cold": sum(s > c for s, c in zip(shared, cold)),
            "pairs_shared_gt_k": sum(s > args.plays for s in shared),
            "shared_diff_histogram": dict(sorted(hist.items())),
            # what clearing costs: extra pages the probe reads because the cache was emptied
            "avg_probe_reads_shared_D": round(sum(r["probe_D"] for r in rs) / len(rs), 2),
            "avg_probe_reads_cleared_D": round(sum(r["cleared_D"] for r in rs) / len(rs), 2),
            "probe_scans": sorted({r["probe_scan"] for r in rs}),
            "warm_scans": sorted({r["warm_scan"] for r in rs}),
        }
        b = summary["by_buffers"][buffers]
        print(f"{buffers:>6} {len(rs):>6} {max(cold):>15} {max(shared):>17} "
              f"{b['pairs_shared_gt_cold']:>14} {b['pairs_shared_gt_k']:>11} {max(cleared):>18}")
    print(f"repeatability: {repeat_same} of {repeat_checks} repeated measurements gave identical counts")
    with open(os.path.join(args.out, f"pg_cross_query_seed{args.seed}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote {path} ({len(out)} rows) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    try:
        main()
    except pg.PgError as e:
        raise SystemExit(f"error: {e}")
