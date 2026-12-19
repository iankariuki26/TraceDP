# TraceDP

**The noisy answer is private. The page reads are not.**

TraceDP measures what a shared buffer pool leaks across differentially private
queries, and tests whether clearing the cache between queries stops the leak.

Ian Kariuki, University of Virginia. Final project for CS 4501 Data Privacy, Fall 2026.

> **Status:** work in progress. The results below are preliminary. All data is synthetic.

## Overview

Differential privacy (DP) adds noise to a query's answer so that no one can tell
whether a particular person is in the data. The database still does more work when
more rows match: an index lookup reads roughly one page from disk for every page
that holds a matching row. An observer who sees how many pages a query read, for
example through storage access logs or response time, can recover what the noise
was meant to hide.

```
analyst --query--> database engine --+--> noisy answer          protected by DP
                                     |
                                     +--> pages read from disk  not protected
```

The usual remedy is to hide the read count as well, by adding a random number of
dummy page reads to every query. TraceDP asks whether that remedy still holds when
queries share a cache. One query changes which pages are cached, and that can
shift the next query's read count by more than the padding was sized to cover.

### Why a shared cache matters

A cache has limited room, so loading one extra page pushes another page out. With
a cache that holds three pages:

1. Without the target user, a sequence of queries keeps touching pages A, B and C.
   All three stay cached, and later touches cost no disk reads.
2. With the target user, an earlier query also touches one extra page, X. Loading
   X pushes out A.
3. The next query needs A (a miss, which pushes out B), then B (a miss, which
   pushes out C), then C (a miss as well).

One extra page from one user became three extra disk reads. Padding sized for a
one-page change does not cover a three-page change.

## Research question

> In an index-backed DP query engine, how much does the page-read count leak beyond
> the noisy answer, and does per-query padding of that count still hold when queries
> share a buffer pool?

| Hypothesis | Claim                                                                                                                                               |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| **H1**     | With DP on the answer only, the read count reveals membership far better than the answer does.                                                      |
| **H2**     | Padding the read count with DP noise protects a single query.                                                                                       |
| **H3**     | With a shared cache, a warm-up query followed by a probe leaks more than the padding covers. Clearing the cache for every query removes the excess. |

## Threat model

| Element        | Definition                                                      |
| -------------- | --------------------------------------------------------------- |
| Protected      | Whether a target user is in a listening-history table           |
| Privacy unit   | One user: all of their rows, capped at *k*                      |
| Observer sees  | Each query's noisy answer and its number of physical page reads |
| Observer knows | Every row except the target's; may issue sequences of queries   |
| Out of scope   | Which pages are read, CPU caches, a malicious engine            |

## Approach

The testbed is **microdb**, a small Python database engine with a table file, an LRU
buffer pool and a B+ tree index. Every page read passes through one method, so read
counts are exact and repeatable.

An unmodified **PostgreSQL 18**, running in Docker, serves as a realism check. It
holds the same data, and its read counts come from its own per-query buffer
statistics.

One engine is run in several configurations:

| Setup                | Answer noise | Read padding | Cache between queries |
| -------------------- | ------------ | ------------ | --------------------- |
| DP answer only       | on           | off          | shared                |
| Full table scan      | on           | not needed   | shared                |
| Padded, shared cache | on           | on           | shared                |
| Padded, cold cache   | on           | on           | cleared per query     |

Each setup is scored by an **auditor**. It runs the same queries on two databases
that differ in one user, picks the event that best separates them on half of the
runs, and scores that event on the other half. The result is a lower bound on the
real privacy loss ε at 95% confidence (exact binomial limits), which is then
compared with the ε the system claims.

## Preliminary results

Setting: a table of 50,000 plays (196 pages), per-user cap *k* = 25, and padding
set to ε = 1 and δ = 10⁻⁶. Padded setups use 100,000 simulated runs per database;
the others use 4,000. Each column is the hardest case found for that seed with a
32-page cache. "Audited ε" is a lower bound at 95% confidence.

| Setup                      | Claimed ε | Audited ε (seeds 1 / 2 / 3)                  |
| -------------------------- | --------- | -------------------------------------------- |
| Noisy answer               | 0.5       | 0.36 / 0.36 / 0.43                           |
| Read count, no padding     | none      | 6.3 / 6.3 / 6.3 (ceiling for this many runs) |
| Full table scan            | 0         | 0.00 / 0.00 / 0.00                           |
| Padded reads, cold cache   | 1         | 0.97 / 0.81 / 0.92                           |
| Padded reads, shared cache | 1         | **1.21 / 1.17 / 1.12**                       |

On a cold cache, removing the target changed the probe query's read count by 21 to
25 pages, within the padding's bound of 25. After a warm-up query on a shared
cache, the change was 29 to 31 pages. With a 64-page cache (seed 1) the shared
setup audited at 1.09.

The audits agree with exact calculation. For padding sized to *k* = 25, a 25-page
change gives ε = 1.00 exactly and a 31-page change gives ε = 1.24; the audited
lower bounds for those two cases were 0.97 and 1.21.

**Larger table.** On 200,000 plays (782 pages, seed 1) the shared-cache change
reached 29 pages with a 32-page cache and 26 to 27 pages with 16-, 64- and
128-page caches; with 256 pages there was no excess. The 32-page case audited at 1.14
against 0.96 on a cold cache.

**Cost.** The padding adds a fixed 371 dummy reads per query on average, whatever
the table size, so it only beats a full scan on larger tables. Pages read per
query for a rare-song lookup:

| Rows | Full scan | Index only (leaks) | Index + padding | Padding vs full scan |
| --- | --- | --- | --- | --- |
| 50,000 | 196 | 24 | 395 | 2.0x |
| 100,000 | 391 | 19 | 390 | 1.0x |
| 200,000 | 782 | 15 | 386 | 0.49x |
| 500,000 | 1,954 | 13 | 384 | 0.20x |
| 1,000,000 | 3,907 | 10 | 381 | 0.10x |

An earlier single-query probe (`privacy/h1_probe.py`, 20 targets, one seed) guessed
membership correctly 90% of the time from the read count, against 61% from the
noisy answer at ε = 0.5.

### PostgreSQL check

The same exact-count measurements, repeated on an unmodified PostgreSQL 18. A page
read here is what `EXPLAIN (ANALYZE, BUFFERS)` reports as "shared read": a page
the query had to bring into PostgreSQL's cache. PostgreSQL is not modified, so no
padding is added and these are raw read counts.

> Run on PostgreSQL 18.7 from the official `postgres:18` Docker image.
> `bash postgres/run_postgres.sh` reruns everything in this section.

**Single query.** 50,000 plays in 271 pages, and the same 20 targets as the microdb
probe. Each query ran alone on an empty cache, on the table with and without the
target.

| Query | Plan PostgreSQL chose | Targets whose removal changed the read count |
| --- | --- | --- |
| `sum(ms_played)` | bitmap index scan, then heap | 17 of 20 |
| `count(*)` | index-only scan | 0 of 20 |
| `count(*)`, visibility map cleared | index-only scan with heap fetches | 17 of 20 |

A sum has to fetch the matching rows, so its read count follows the number of
pages that hold a match, as in microdb. A count is answered from the index alone
once VACUUM has marked the table's pages all-visible, and the read count then
stays the same. Clearing the visibility map stands for a table that has been
written to since its last VACUUM, and there the difference returns.

**Across queries.** Ten worst-case targets (seed 1), 25 warm-up queries each. The
table shows the largest change in the probe's read count when the target is
removed.

| Cache (pages) | Cold cache | After a warm-up | Warm-up, then cache cleared | Pairs above *k* = 25 |
| --- | --- | --- | --- | --- |
| 16 | 24 | 24 | 24 | 0 of 250 |
| 32 | 24 | **28** | 24 | 20 of 250 |
| 64 | 24 | **27** | 24 | 16 of 250 |
| 128 | 24 | 23 | 24 | 0 of 250 |

The excess appears on PostgreSQL too, with 32- and 64-page caches. In the largest
case the probe found four of its pages still cached on the table without the
target, and none on the table with the target, whose extra pages had pushed them
out. Emptying the cache between the two queries (`pg_buffercache_evict_all`, new
in PostgreSQL 18) returned every one of the 1,000 pairs to its cold-cache
difference. All 40 repeated measurements gave identical counts.

If the microdb padding were applied to these counts, a 24-page change would give
ε = 0.96 and a 28-page change ε = 1.12, against a claimed 1.0. Those two figures
are computed from the padding's exact distribution; nothing was padded or audited
on PostgreSQL.

### What these results do not show

- **Worst-case target only.** The excess appears for a constructed user whose 25
  plays are all of one rare song. For 20 ordinary targets the shared-cache change
  was at most 4 pages, well inside the bound.
- **Cache-size dependent.** On the 196-page table the excess appeared with 32- and
  64-page caches, in a single case with 16 pages, and not at all with 128. On the
  782-page table it appeared up to 128 pages and not with 256.
- **Modest size.** Audited ε was about 1.1 to 1.2 against a claimed 1.0.
- **Padding cost.** Below about 100,000 rows the padding costs more page reads than
  a full scan. The cost table uses rare-song lookups and one seed, and it does not
  include the cost of clearing the cache between queries.
- **PostgreSQL: raw counts, small caches, one seed.** The PostgreSQL check measures
  exact read counts only; it has no padding and no audit. The excess needed a cache
  of 32 or 64 pages (256 or 512 kB), which stands in for a table much larger than
  the cache. PostgreSQL's default cache is 128 MB, and on a table this small it
  would hold everything. PostgreSQL's cache also holds index and catalog pages, so
  its cache sizes are not directly comparable with microdb's.
- **Simulated noise.** Read counts are exact for a fixed database and query
  sequence, so the audit adds fresh padding noise to those counts. The script
  checks this against real padded runs first.
- **Padding guarantee checked by computation, not by review.** `privacy/check_padding.py`
  verifies the padding's (ε, δ) claim exactly for the settings used. No one else has
  reviewed the argument.

## Repository layout

```
file_manager.py      disk blocks and in-memory pages
buffer_manager.py    LRU buffer pool with counters, a trace, and cache reset
record_manager.py    rows, slots, table scans
catalog.py           tables that describe tables
query_engine.py      select, project, count
btree.py             B+ tree index
test_btree.py        engine tests
measure_index.py     index versus full scan timing

privacy/
  workload.py        synthetic data; the database with and without a target user
  engine.py          runs a count under one setup; reports the answer and page reads
  dp.py              answer noise and read padding
  check_padding.py   exact verification of the padding's (epsilon, delta) claim
  auditor.py         epsilon lower bound from two sets of runs
  run_cross_query.py exact read counts, cold versus after a warm-up
  run_audit.py       audited epsilon for every setup
  run_cost.py        pages read per query against table size
  test_privacy.py    sixteen checks with known answers
  summary.py         one table from the files in results/
  make_figures.py    draws the figures in figures/ from the files in results/
  h1_probe.py        the original single-query probe

postgres/
  pg.py              runs PostgreSQL 18 in Docker; loads tables; measures page reads
  run_single.py      one query: does removing a user change the read count?
  run_cross_query.py read counts on a cold, a shared and a cleared cache
  run_postgres.sh    starts the container and runs both checks

results/             output of the experiment scripts (CSV and JSON)
figures/             the four figures (PDF and PNG) and their captions
reproduce.sh         reruns every microdb check and experiment
```

## Getting started

Requires Python 3.10 or newer. The engine and experiments use only the standard
library.

```bash
# engine tests
python3 test_btree.py
python3 test_btree.py --unit

# checks for the experiment code
python3 -m privacy.test_privacy

# exact verification of the padding guarantee
python3 -m privacy.check_padding

# single-query probe: read count versus noisy answer
python3 privacy/h1_probe.py .

# exact read counts: cold cache versus after a warm-up query
python3 -m privacy.run_cross_query --seed 1 --canary --other-warmups 50 --frames 16 32 64 128

# audited epsilon for every setup, on the hardest case found above
python3 -m privacy.run_audit --seed 1 --frames 32 --trials 100000
```

To rerun everything in one go (about eight minutes):

```bash
bash reproduce.sh
```

The PostgreSQL check needs Docker and nothing else: no database driver and no
local PostgreSQL. With Docker Desktop open (about 15 minutes):

```bash
bash postgres/run_postgres.sh
```

To redraw the figures from whatever is in `results/` (this step alone needs
matplotlib: `pip install matplotlib`):

```bash
python3 -m privacy.make_figures
```

Run the commands from the repository root, in this order: `run_audit` reads the
file that `run_cross_query --canary` writes for the same seed. Each experiment
script takes `--help`. Results are written to `results/`, and runs are
deterministic for a given seed.

## Roadmap

- More seeds on the larger table, and the cost of clearing the cache per query
- A search over longer query sequences
- Clamped SUM queries and range queries
- PostgreSQL with more seeds, and with a default-sized cache on a table that
  outgrows it

## Background and credits

microdb grew out of UVA's Advanced Databases for Data Science, where I learned to
build a database from the storage layer up. The file manager, record manager,
catalog, query engine and engine tests are the course's code, kept as provided.
The B+ tree's search, insert, split and range methods are my implementation, and
the buffer manager was rewritten for this project with cache reset, counters and a
trace. Everything under `privacy/` is new for this project.

The experiment code was drafted with an AI assistant (Claude). The final report
records what was suggested, how it was checked, and what was kept.

## References

1. Z. Ratliff and S. Vadhan. *A Framework for Differential Privacy Against Timing Attacks.* ACM CCS 2024.
2. Z. Ratliff, N. Berrios and J. Mickens. *Timing Attacks on Differential Privacy are Practical.* ACM CCS 2025.
3. B. Ghazi et al. *On Differential Privacy and Caching.* TPDP 2026.
4. S. Eskandarian and M. Zaharia. *ObliDB: Oblivious Query Processing for Secure Databases.* PVLDB 2019.
5. F. Boenisch et al. *Side-Channel Attacks on Query-Based Data Anonymization.* ACM CCS 2021.
6. A. Haeberlen, B. Pierce and A. Narayan. *Differential Privacy Under Fire.* USENIX Security 2011.
