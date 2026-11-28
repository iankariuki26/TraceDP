"""Talk to the PostgreSQL server used for the realism check.

The server is a stock PostgreSQL 18 inside a Docker container named
`tracedp-pg` (run_postgres.sh starts it). Every call here goes through
`docker exec`, so nothing has to be installed on the host besides Docker
and Python: no database driver, no open network port.

How a page read is measured
    EXPLAIN (ANALYZE, BUFFERS) reports, for each query, how many 8 kB pages
    it found in PostgreSQL's cache ("shared hit") and how many it had to
    bring in from outside the cache ("shared read"). "Shared read" is the
    PostgreSQL counterpart of a buffer-pool miss in microdb.

How the cache is emptied
    PostgreSQL's cache (shared_buffers) is emptied by restarting the server.
    A restart also resets the eviction clock, so every measurement starts
    from the same state. The cache size is set at that restart.

Settings changed from the defaults (everything else is stock):
    shared_buffers   set per measurement (the cache size under test)
    autovacuum = off so no background cleanup changes the tables mid-run
    fsync = off      faster loading; the data is synthetic and thrown away
    max_connections = 10, listen_addresses = '' (local socket only)
"""

from __future__ import annotations

import json
import os
import random
import shlex
import subprocess

CONTAINER = os.environ.get("TRACEDP_PG_CONTAINER", "tracedp-pg")
# The command prefix that runs something next to the server. Override it to
# use a PostgreSQL that is not in Docker (it must run as the postgres OS user).
EXEC = shlex.split(os.environ.get("TRACEDP_PG_EXEC", f"docker exec -i -u postgres {CONTAINER}"))
PGDATA = os.environ.get("TRACEDP_PGDATA", "/tmp/tracedp-data")
PORT = os.environ.get("TRACEDP_PG_PORT", "5432")
DB = "tracedp"
PAGE_KB = 8                       # PostgreSQL page size
LOAD_BUFFERS = 16384              # 128 MB cache while loading tables

PSQL = f"psql -h /tmp -p {PORT} -U postgres -X -q -At -v ON_ERROR_STOP=1"

CONF = f"""
autovacuum = off
fsync = off
max_connections = 10
listen_addresses = ''
unix_socket_directories = '/tmp'
port = {PORT}
"""


class PgError(RuntimeError):
    pass


def sh(script: str, stdin: str | None = None) -> str:
    """Run a bash script next to the server; return what it printed."""
    try:
        r = subprocess.run(EXEC + ["bash", "-c", script], input=stdin,
                           capture_output=True, text=True)
    except FileNotFoundError:
        raise PgError(f"could not run {EXEC[0]!r}. Is Docker installed and on your PATH?")
    if r.returncode != 0:
        hint = ""
        if "No such container" in r.stderr or "is not running" in r.stderr:
            hint = "\nThe container is not running. Start it with: bash postgres/run_postgres.sh"
        elif "Cannot connect to the Docker daemon" in r.stderr:
            hint = "\nDocker is installed but not running. Open Docker Desktop and try again."
        raise PgError(f"command failed:\n{r.stderr.strip()}{hint}")
    return r.stdout


def _restart_cmd(buffers: int) -> str:
    return (f'pg_ctl -D {PGDATA} -m fast -w -l {PGDATA}/server.log '
            f'-o "-c shared_buffers={buffers * PAGE_KB}kB" restart >/dev/null </dev/null '
            f'|| {{ echo "the server did not start; last lines of its log:" >&2; '
            f'tail -n 15 {PGDATA}/server.log >&2; exit 1; }}')


def restart(buffers: int = LOAD_BUFFERS) -> None:
    """Restart the server with a cache of `buffers` pages. The cache starts empty."""
    sh(_restart_cmd(buffers))


def setup() -> str:
    """Create the data directory and the database if they are missing, start
    the server, and return its version string."""
    sh(f"""
if [ ! -s {PGDATA}/PG_VERSION ]; then
  initdb -D {PGDATA} -U postgres -A trust --no-sync >/dev/null
  cat >> {PGDATA}/postgresql.conf <<'EOF'
{CONF}
EOF
fi""")
    restart()
    sh(f"{PSQL} -d postgres -c \"SELECT 1 FROM pg_database WHERE datname = '{DB}'\" | grep -q 1 "
       f"|| {PSQL} -d postgres -c 'CREATE DATABASE {DB}'")
    sql("CREATE EXTENSION IF NOT EXISTS pg_buffercache; CREATE EXTENSION IF NOT EXISTS pg_visibility;")
    return sql("SHOW server_version").strip()


def sql(script: str) -> str:
    """Run SQL statements in one session and return the plain output."""
    return sh(f"{PSQL} -d {DB} -f -", stdin=script)


# ---------------------------------------------------------------- tables

def with_ms(rows, seed: int):
    """(user, song, region) -> (user, song, region, ms_played). The extra column
    gives SUM() something to add up; it comes from its own random stream so the
    row order is exactly the one privacy/workload.py produces."""
    rng = random.Random(seed + 1000)
    return [(u, s, r, rng.randrange(10_000, 300_000)) for u, s, r in rows]


def load(table: str, rows, remove_user: int | None = None) -> int:
    """Fresh table holding `rows` in arrival order, with a B-tree on song_id.

    remove_user: after loading, DELETE that user's rows and VACUUM. The other
    rows stay where they are (this is the "in place" neighbour D').
    Finishes with VACUUM + CHECKPOINT so every page is marked all-visible and
    nothing is left to clean up during a measurement. Returns the page count.
    """
    data = "".join(f"{u}\t{s}\t{r}\t{ms}\n" for u, s, r, ms in rows)
    script = (f"DROP TABLE IF EXISTS {table};\n"
              f"CREATE TABLE {table}(user_id int, song_id int, region int, ms_played int);\n"
              f"COPY {table} FROM STDIN;\n{data}\\.\n"
              f"CREATE INDEX {table}_song ON {table}(song_id);\n")
    if remove_user is not None:
        script += f"CHECKPOINT;\nVACUUM {table};\nDELETE FROM {table} WHERE user_id = {remove_user};\n"
    script += (f"CHECKPOINT;\nVACUUM (ANALYZE) {table};\nVACUUM {table};\nCHECKPOINT;\n"
               f"SELECT relpages, relallvisible FROM pg_class WHERE relname = '{table}';\n")
    pages, visible = sql(script).strip().splitlines()[-1].split("|")
    if pages != visible:
        raise PgError(f"{table}: only {visible} of {pages} pages are marked all-visible")
    return int(pages)


def clear_visibility_map(table: str) -> None:
    """Forget which pages are all-visible, as if every page had been written
    to since the last VACUUM. An index-only scan then has to visit the table."""
    sql(f"SELECT pg_truncate_visibility_map('{table}'); CHECKPOINT;")


# ---------------------------------------------------------------- measuring

EVICT = "SELECT 'evicted', buffers_evicted FROM pg_buffercache_evict_all();"


def _nodes(node, acc):
    acc.append(node)
    for child in node.get("Plans", []):
        _nodes(child, acc)
    return acc


def _parse(doc) -> dict:
    """Pick the numbers we use out of one EXPLAIN (FORMAT JSON) result."""
    root = doc[0]["Plan"]
    nodes = _nodes(root, [])
    scans = [n["Node Type"] for n in nodes if "Scan" in n["Node Type"]]
    return {
        "scan": " + ".join(scans),
        "read": root.get("Shared Read Blocks", 0),          # pages brought into the cache
        "hit": root.get("Shared Hit Blocks", 0),            # pages already in the cache
        "index_read": sum(n.get("Shared Read Blocks", 0) for n in nodes
                          if n["Node Type"] == "Bitmap Index Scan"),
        "heap_fetches": sum(n.get("Heap Fetches", 0) for n in nodes),
        "planning_read": doc[0].get("Planning", {}).get("Shared Read Blocks", 0),
    }


def measure(buffers: int, statements: list[str]) -> list[dict]:
    """Empty the cache (restart with `buffers` pages), then run `statements`
    one after another in ONE session. Each statement is either a query, which
    is run under EXPLAIN (ANALYZE, BUFFERS), or pg.EVICT, which empties the
    cache in place. Returns one parsed result per query, in order.
    """
    lines = [s if s == EVICT else f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {s};" for s in statements]
    out = sh(f"{_restart_cmd(buffers)} && {PSQL} -d {DB} -f -", stdin="\n".join(lines) + "\n")
    results, pos, dec = [], 0, json.JSONDecoder()
    while True:
        start = out.find("[", pos)
        if start < 0:
            break
        doc, pos = dec.raw_decode(out, start)
        results.append(_parse(doc))
    wanted = sum(s != EVICT for s in statements)
    if len(results) != wanted:
        raise PgError(f"expected {wanted} query results, got {len(results)}:\n{out[:500]}")
    return results


def settings() -> dict:
    """The settings that matter for reading the results, as the server reports them."""
    names = ("server_version", "block_size", "autovacuum", "fsync", "io_method",
             "effective_io_concurrency", "max_connections")
    out = {}
    for n in names:
        try:
            out[n] = sql(f"SHOW {n}").strip()
        except PgError:                     # setting does not exist in this version
            out[n] = None
    return out
