"""Print one table from the files in results/. Run from TraceDP:

    python3 -m privacy.summary
"""

from __future__ import annotations

import glob
import json
import sys

from privacy import check_padding


def main(folder: str = "results") -> None:
    files = sorted(glob.glob(f"{folder}/audit_*.json"))
    if not files:
        print(f"no audit files in {folder}/ yet; run privacy.run_cross_query and privacy.run_audit first")
        return
    print("Audited epsilon (95% lower bound). 'diff' = pages by which the probe's exact read count")
    print("changes when the target user is removed.\n")
    print(f"{'rows':>8} {'seed':>4} {'cache':>5} | {'cold diff':>9} {'shared diff':>11} | "
          f"{'answer':>7} {'no padding':>10} {'full scan':>9} {'padded cold':>11} {'padded shared':>13}")
    for f in sorted(files, key=lambda f: (json.load(open(f)).get("rows", 50025), f)):
        j = json.load(open(f))
        m = j["exact_reads"]
        e = [r["eps_lower"] for r in j["results"]]
        print(f"{j.get('rows', 50025):>8} {j['seed']:>4} {j['frames']:>5} | {m['D']['cold'] - m['Dp']['cold']:>9} "
              f"{m['D']['shared'] - m['Dp']['shared']:>11} | {e[0]:>7.3f} {e[1]:>10.3f} "
              f"{e[2]:>9.3f} {e[3]:>11.3f} {e[4]:>13.3f}")
    j = json.load(open(files[0]))
    print(f"\nclaimed epsilon: answer {j['results'][0]['claimed_eps']}, padded reads {j['eps_trace']} "
          f"(delta {j['delta']}), k = {j['k']}, average padding {j['avg_padding']} reads per query")
    try:
        import csv
        rows = list(csv.DictReader(open(f"{folder}/cost_by_table_size.csv")))
    except FileNotFoundError:
        rows = []
    if rows:
        print("\nPages read per query for a rare-song lookup, against table size")
        print(f"{'rows':>8} {'full scan':>10} {'index only':>11} {'index + padding':>16} {'padding vs full scan':>21}")
        for r in rows:
            print(f"{int(r['rows']):>8} {int(r['full_scan_reads']):>10} {float(r['index_reads_rare']):>11.1f} "
                  f"{float(r['padded_rare']):>16.1f} {float(r['padded_rare_vs_full_scan']):>20.2f}x")
    postgres(folder, j["k"], j["eps_trace"], j["delta"])


def postgres(folder: str, k: int, eps: float, delta: float) -> None:
    """The PostgreSQL check, if postgres/run_postgres.sh has been run."""
    for f in sorted(glob.glob(f"{folder}/pg_single_seed*.json")):
        j = json.load(open(f))
        print(f"\nPostgreSQL {j['server']['server_version']}, single query (seed {j['seed']}, {j['rows']} rows in "
              f"{j['pages']} pages).\nTargets out of {j['targets']} whose removal changes the page-read count:")
        print(f"{'query':<12} {'plan PostgreSQL chose':<38} {'in place':>9} {'reload':>7}")
        for q, r in j["by_query"].items():
            print(f"{q:<12} {' | '.join(r['scans']):<38} {r['differ_in_place']:>9} {r['differ_reload']:>7}")
    pmf = check_padding.pad_pmf(k, eps, delta)
    for f in sorted(glob.glob(f"{folder}/pg_cross_query_seed*.json")):
        j = json.load(open(f))
        print(f"\nPostgreSQL {j['server']['server_version']}, cross-query (seed {j['seed']}, {j['targets']} worst-case "
              f"targets, k = {j['k']}).\n'diff' = pages by which the probe's exact read count changes when the target is removed.")
        print("'eps if padded' is computed, not measured: the exact epsilon the microdb padding")
        print(f"(k = {k}, eps = {eps}, delta = {delta}) would give for a difference that large.")
        print(f"{'cache':>6} {'pairs':>6} | {'cold diff':>9} {'shared diff':>11} {'cleared diff':>12} | "
              f"{'pairs > k':>9} | {'eps if padded: cold':>19} {'shared':>7} {'cleared':>8}")
        for b, r in j["by_buffers"].items():
            e = [check_padding.exact_eps(pmf, r[key], delta)
                 for key in ("max_cold_diff", "max_shared_diff", "max_cleared_diff")]
            print(f"{b:>6} {r['pairs']:>6} | {r['max_cold_diff']:>9} {r['max_shared_diff']:>11} "
                  f"{r['max_cleared_diff']:>12} | {r['pairs_shared_gt_k']:>9} | {e[0]:>19.2f} {e[1]:>7.2f} {e[2]:>8.2f}")
        print(f"repeat check: {j['repeat_identical']} of {j['repeat_checks']} repeated measurements gave identical counts")


if __name__ == "__main__":
    main(*sys.argv[1:2])
