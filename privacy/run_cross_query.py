"""Cross-query measurement (the mechanism check for H3). Run from TraceDP:

    python3 -m privacy.run_cross_query --seed 1 --targets 20 --frames 16 64

Question: does a warm-up query change how much the NEXT query's page-read
count depends on one user?

For each target user we build D (with the user) and D' (without), and compare
the probe query's read count on the two databases:
    cold   : probe alone, on an empty cache
    shared : warm-up query first, then the probe on the same cache
No noise is added here. Read counts are exact and repeatable, so this shows
the raw size of the effect that any padding would have to cover.
Results go to results/cross_query_*.csv and a summary .json next to it.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import tempfile
import time

from privacy.engine import Engine, Config
from privacy.workload import (make_rows, load, make_neighbour, rarest_song_targets,
                              songs_of, rows_per_song, with_canary)

FIELDS = ["seed", "removal", "frames", "probe_song", "target", "target_rows_in_probe",
          "warm_song", "warm_rows", "target_rows_in_warm",
          "cold_D", "cold_Dp", "warm_reads_D", "warm_reads_Dp",
          "probe_D", "probe_Dp", "probe_evictions_D", "probe_evictions_Dp"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--targets", type=int, default=20)
    ap.add_argument("--frames", type=int, nargs="+", default=[16, 64])
    ap.add_argument("--removal", choices=["in_place", "reload"], default="in_place")
    ap.add_argument("--other-warmups", type=int, default=25,
                    help="warm-up songs the target did NOT play, as a comparison group")
    ap.add_argument("--users", type=int, default=2000)
    ap.add_argument("--songs", type=int, default=300)
    ap.add_argument("--plays", type=int, default=25, help="plays per user = the cap k")
    ap.add_argument("--canary", action="store_true",
                    help="worst-case target: add a user whose k plays are ALL of the probe song")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    rows = make_rows(args.seed, args.users, args.songs, args.plays)
    per_song = rows_per_song(rows)
    targets = rarest_song_targets(rows, args.targets)
    plain = Config(cache="shared", answer_noise=False)      # no noise: exact counts
    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    tag = f"seed{args.seed}_{args.removal}" + ("_canary" if args.canary else "")
    if (args.users, args.songs, args.plays) != (2000, 300, 25):     # non-default table
        tag += f"_u{args.users}_s{args.songs}_k{args.plays}"
    csv_path = os.path.join(args.out, f"cross_query_{tag}.csv")
    out_rows = []
    t0 = time.time()

    base = tempfile.mkdtemp()
    try:
        d_dir = os.path.join(base, "D")
        if not args.canary:
            load(d_dir, rows)
        base_rows = rows
        for i, (probe, target) in enumerate(targets):
            if args.canary:
                # A new user (the canary) whose k plays are all of the probe song,
                # arriving at random moments. This is the largest change one user
                # is allowed to make to this query, so it tests the padding's bound.
                target = args.users + i
                rows = with_canary(base_rows, probe, target, args.plays, args.seed * 1000 + i)
                d_dir = os.path.join(base, f"D_{i}")
                load(d_dir, rows)
                per_song = rows_per_song(rows)
            dp_dir = os.path.join(base, f"Dp_{i}")
            make_neighbour(d_dir, dp_dir, rows, target, args.removal)
            played = songs_of(rows, target)
            others = [s for s in sorted(per_song) if s not in played]
            pick = random.Random(args.seed * 1000 + i)          # repeatable per target
            warmups = sorted(s for s in played if s != probe) + pick.sample(others, min(args.other_warmups, len(others)))
            tree_D = tree_Dp = None
            for frames in args.frames:
                eD, eDp = Engine(d_dir, frames, tree_D), Engine(dp_dir, frames, tree_Dp)
                tree_D, tree_Dp = eD.tree, eDp.tree          # build each index once
                eD.cold(); cold_D = eD.count(probe, plain, rng).observed_reads
                eDp.cold(); cold_Dp = eDp.count(probe, plain, rng).observed_reads
                for w in warmups:
                    res = {}
                    for name, e in (("D", eD), ("Dp", eDp)):
                        e.cold()
                        warm = e.count(w, plain, rng)          # warm-up, starts cold
                        obs = e.count(probe, plain, rng)       # probe, on the cache the warm-up left
                        res[name] = (warm.observed_reads, obs.observed_reads, obs.evictions)
                    out_rows.append(dict(zip(FIELDS, [
                        args.seed, args.removal, frames, probe, target, played.get(probe, 0),
                        w, per_song[w], played.get(w, 0), cold_D, cold_Dp,
                        res["D"][0], res["Dp"][0], res["D"][1], res["Dp"][1], res["D"][2], res["Dp"][2]])))
                eD.close(); eDp.close()
            shutil.rmtree(dp_dir)
            if args.canary:
                shutil.rmtree(d_dir)
            print(f"target {i + 1}/{len(targets)} done ({time.time() - t0:.0f}s)", flush=True)
    finally:
        shutil.rmtree(base)

    with open(csv_path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(out_rows)

    summary = {"seed": args.seed, "removal": args.removal, "k": args.plays, "targets": len(targets),
               "rows": len(rows), "canary": args.canary, "users": args.users, "songs": args.songs,
               "by_frames": {}}
    print(f"\nk (per-user cap) = {args.plays}.  diff = probe reads on D minus probe reads on D'")
    print(f"{'frames':>6} {'pairs':>6} {'max|cold diff|':>15} {'max|shared diff|':>17} {'shared > cold':>14} {'shared > k':>11}")
    for frames in args.frames:
        rs = [r for r in out_rows if r["frames"] == frames]
        cold = [abs(r["cold_D"] - r["cold_Dp"]) for r in rs]
        shared = [abs(r["probe_D"] - r["probe_Dp"]) for r in rs]
        bigger = sum(s > c for s, c in zip(shared, cold))
        over_k = sum(s > args.plays for s in shared)
        hist = {}
        for s in shared:
            hist[s] = hist.get(s, 0) + 1
        summary["by_frames"][frames] = {"pairs": len(rs), "max_cold_diff": max(cold), "max_shared_diff": max(shared),
                                        "pairs_shared_gt_cold": bigger, "pairs_shared_gt_k": over_k,
                                        "shared_diff_histogram": dict(sorted(hist.items()))}
        print(f"{frames:>6} {len(rs):>6} {max(cold):>15} {max(shared):>17} {bigger:>14} {over_k:>11}")
    with open(os.path.join(args.out, f"cross_query_{tag}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote {csv_path} ({len(out_rows)} rows) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
