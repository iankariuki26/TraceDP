"""Single-query check on PostgreSQL (the counterpart of privacy/h1_probe.py).
Run from TraceDP, with the container up (see postgres/run_postgres.sh):

    python3 -m postgres.run_single --seed 1 --targets 20

Question: on an unmodified PostgreSQL, does the number of pages a query reads
change when one user's rows are removed?

Same synthetic data and the same 20 targets as the microdb probe: for each of
the 20 rarest songs, the target is one listener of that song. D holds
everyone. D' is D without the target, built two ways:
    in_place : DELETE the target's rows, then VACUUM. No other row moves.
    reload   : load a fresh table without the target's rows.
Each query runs alone on an empty cache, and we record "shared read", the
number of pages PostgreSQL had to bring into its cache.

Three queries on the probe song:
    sum          SELECT sum(ms_played) ...   has to fetch the matching rows
    count        SELECT count(*) ...         can be answered from the index
    count_stale  the same count, after the visibility map is cleared, which
                 stands for a table whose pages were written to since the
                 last VACUUM. PostgreSQL then has to check the rows again.
No noise is added. Results go to results/pg_single_seed{S}.csv and .json.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time

from postgres import pg
from privacy.workload import make_rows, rarest_song_targets

QUERIES = {
    "sum": "SELECT sum(ms_played) FROM {t} WHERE song_id = {s}",
    "count": "SELECT count(*) FROM {t} WHERE song_id = {s}",
}
VARIANTS = ["sum", "count", "count_stale"]
FIELDS = ["seed", "probe_song", "target", "query", "scan_D",
          "reads_D", "reads_in_place", "reads_reload", "true_count_D", "true_count_Dp"]


def cold(buffers: int, table: str, query: str, song: int) -> dict:
    """One query on its own, on an empty cache."""
    return pg.measure(buffers, [QUERIES[query].format(t=table, s=song)])[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--targets", type=int, default=20)
    ap.add_argument("--buffers", type=int, default=16384, help="cache size in 8 kB pages (default 128 MB)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    version = pg.setup()
    print(f"PostgreSQL {version}")
    base = make_rows(args.seed)
    rows = pg.with_ms(base, args.seed)
    targets = rarest_song_targets(base, args.targets)
    per_song: dict[int, int] = {}
    for _, s, _ in base:
        per_song[s] = per_song.get(s, 0) + 1
    t0 = time.time()

    pages = pg.load("d", rows)
    pg.load("d_stale", rows)                    # a second copy of D for the stale-map case
    pg.clear_visibility_map("d_stale")
    print(f"D: {len(rows)} rows in {pages} pages")

    out = []
    for i, (song, target) in enumerate(targets):
        mine = sum(1 for u, s, _ in base if u == target and s == song)
        pg.restart()
        pg.load("dp", rows, remove_user=target)                          # in place
        pg.load("dr", [r for r in rows if r[0] != target])               # reload
        m = {}
        for q in QUERIES:
            m[q] = [cold(args.buffers, t, q, song) for t in ("d", "dp", "dr")]
        pg.clear_visibility_map("dp")
        pg.clear_visibility_map("dr")
        m["count_stale"] = [cold(args.buffers, t, "count", song) for t in ("d_stale", "dp", "dr")]
        for q in VARIANTS:
            D, P, R = m[q]
            out.append(dict(zip(FIELDS, [args.seed, song, target, q, D["scan"],
                                         D["read"], P["read"], R["read"],
                                         per_song[song], per_song[song] - mine])))
        s = m["sum"]
        print(f"target {i + 1}/{len(targets)}: song {song}, sum reads D / in place / reload = "
              f"{s[0]['read']} / {s[1]['read']} / {s[2]['read']}  ({time.time() - t0:.0f}s)", flush=True)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"pg_single_seed{args.seed}.csv")
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(out)

    summary = {"seed": args.seed, "targets": len(targets), "rows": len(rows), "pages": pages,
               "buffers": args.buffers, "server": pg.settings(), "by_query": {}}
    print(f"\nTargets (out of {len(targets)}) whose removal changes the page-read count")
    print(f"{'query':<12} {'plan PostgreSQL chose':<38} {'in place':>9} {'reload':>7}")
    for q in VARIANTS:
        rs = [r for r in out if r["query"] == q]
        scans = sorted({r["scan_D"] for r in rs})
        in_place = sum(r["reads_D"] != r["reads_in_place"] for r in rs)
        reload_ = sum(r["reads_D"] != r["reads_reload"] for r in rs)
        summary["by_query"][q] = {"scans": scans, "differ_in_place": in_place, "differ_reload": reload_,
                                  "max_abs_diff_in_place": max(abs(r["reads_D"] - r["reads_in_place"]) for r in rs)}
        print(f"{q:<12} {' | '.join(scans):<38} {in_place:>9} {reload_:>7}")
    with open(os.path.join(args.out, f"pg_single_seed{args.seed}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote {path} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    try:
        main()
    except pg.PgError as e:
        raise SystemExit(f"error: {e}")
