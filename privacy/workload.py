"""Synthetic listening data, and the two neighbouring databases D and D'.

D  holds every user's plays.
D' is D without one target user. Two ways to build it:
    "in_place": copy D, then mark the target's rows as deleted. No other row moves.
    "reload"  : load a fresh table without the target's rows. Later rows shift
                forward, so page contents change (the "layout shift" case).
All data here is synthetic.
"""

from __future__ import annotations

import random
import shutil

from file_manager import FileManager
from buffer_manager import BufferManager
from record_manager import Schema, Layout, TableScan

TABLE = "plays"
BLOCK_SIZE = 4096


def layout() -> Layout:
    return Layout(Schema().add_int_field("user_id")
                          .add_int_field("song_id")
                          .add_int_field("region"))


def make_rows(seed: int, n_users: int = 2000, n_songs: int = 300,
              plays_per_user: int = 25) -> list[tuple[int, int, int]]:
    """(user_id, song_id, region) rows in arrival order.

    Every user contributes exactly `plays_per_user` rows, so that number is the
    per-user cap k. Song popularity is Zipf-like (weight 1/(rank+1)). Same
    generator as privacy/h1_probe.py, so seed 1 reproduces its data.
    """
    rng = random.Random(seed)
    weights = [1 / (i + 1) for i in range(n_songs)]
    rows = []
    for u in range(n_users):
        for _ in range(plays_per_user):
            rows.append((u, rng.choices(range(n_songs), weights)[0], rng.randrange(10)))
    rng.shuffle(rows)
    return rows


def load(db_dir: str, rows) -> None:
    """Write `rows` into a fresh plays table under db_dir."""
    fm = FileManager(db_dir, BLOCK_SIZE)
    bm = BufferManager(fm, 64)
    ts = TableScan(bm, fm, TABLE, layout())
    for u, s, r in rows:
        ts.insert()
        ts.set_int("user_id", u)
        ts.set_int("song_id", s)
        ts.set_int("region", r)
    ts.close()
    bm.flush_all()
    fm.close()


def remove_user_in_place(db_dir: str, user: int) -> int:
    """Mark every row of `user` as deleted. Returns how many rows were removed."""
    fm = FileManager(db_dir, BLOCK_SIZE)
    bm = BufferManager(fm, 64)
    ts = TableScan(bm, fm, TABLE, layout())
    ts.before_first()
    removed = 0
    while ts.next():
        if ts.get_int("user_id") == user:
            ts.delete()
            removed += 1
    ts.close()
    bm.flush_all()
    fm.close()
    return removed


def make_neighbour(d_dir: str, dprime_dir: str, rows, target: int,
                   how: str = "in_place") -> None:
    """Build D' in dprime_dir from the already-loaded D in d_dir."""
    if how == "in_place":
        shutil.copytree(d_dir, dprime_dir)
        remove_user_in_place(dprime_dir, target)
    elif how == "reload":
        load(dprime_dir, [r for r in rows if r[0] != target])
    else:
        raise ValueError(f"unknown removal method {how!r}")


def rarest_song_targets(rows, n: int) -> list[tuple[int, int]]:
    """(song, target_user) for the n songs with the fewest listeners; the target
    is the listener with the lowest user id. Same choice as h1_probe.py."""
    listeners: dict[int, set[int]] = {}
    for u, s, _ in rows:
        listeners.setdefault(s, set()).add(u)
    rare = sorted(listeners, key=lambda s: len(listeners[s]))
    return [(s, sorted(listeners[s])[0]) for s in rare[:n]]


def songs_of(rows, user: int) -> dict[int, int]:
    """song -> number of plays, for one user."""
    out: dict[int, int] = {}
    for u, s, _ in rows:
        if u == user:
            out[s] = out.get(s, 0) + 1
    return out


def rows_per_song(rows) -> dict[int, int]:
    out: dict[int, int] = {}
    for _, s, _ in rows:
        out[s] = out.get(s, 0) + 1
    return out


def with_canary(rows, probe_song: int, canary_user: int, k: int, seed: int):
    """rows plus a canary: one new user whose k plays are ALL of probe_song,
    arriving at random moments. This is the largest change one user is allowed
    to make to a COUNT on that song, so it tests a sensitivity bound of k."""
    rng = random.Random(seed)
    out = list(rows)
    for _ in range(k):
        out.insert(rng.randrange(len(out) + 1), (canary_user, probe_song, rng.randrange(10)))
    return out
