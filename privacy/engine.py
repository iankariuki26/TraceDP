"""Runs COUNT queries on microdb under one configuration and reports what an
observer would see: the (noisy) answer and the number of physical page reads.
"""

from __future__ import annotations

from dataclasses import dataclass

from file_manager import BlockId, Page, FileManager
from buffer_manager import BufferManager
from record_manager import TableScan
from query_engine import Predicate, SelectScan
from btree import build_index, IndexSelectScan

from privacy import dp
from privacy.workload import TABLE, BLOCK_SIZE, layout


class CountingFileManager(FileManager):
    """A file manager that counts physical page reads. This counter is the
    observer's view: real cache misses and dummy padding reads both land here."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reads = 0

    def read(self, block, page) -> None:
        self.reads += 1
        super().read(block, page)


@dataclass(frozen=True)
class Config:
    scan: str = "index"          # "index" (B+ tree lookup) or "full" (whole table)
    cache: str = "shared"        # "shared" (cache persists) or "cold" (cleared per query)
    answer_noise: bool = True
    eps_answer: float = 0.5
    pad: bool = False            # add DP dummy reads
    eps_trace: float = 1.0
    delta_trace: float = 1e-6
    k: int = 25                  # per-user row cap


@dataclass(frozen=True)
class Observation:
    true_count: int              # hidden from the observer
    noisy_answer: float          # released
    true_reads: int              # hidden: cache misses caused by the query itself
    pad: int                     # hidden: dummy reads added
    observed_reads: int          # visible: true_reads + pad
    evictions: int               # hidden: pages pushed out while the query ran


class Engine:
    def __init__(self, db_dir: str, frames: int = 64, tree=None):
        self.fm = CountingFileManager(db_dir, BLOCK_SIZE)
        self.layout = layout()
        # Build the index with a separate pool so it leaves no pages in the
        # cache that the experiments use. Pass `tree` to reuse an index already
        # built for the same database (it lives in memory, so sharing is safe).
        self.tree = tree if tree is not None else build_index(
            BufferManager(self.fm, 64), self.fm, TABLE, self.layout, "song_id")
        self.bm = BufferManager(self.fm, frames)
        self.n_blocks = self.fm.length(TABLE + ".tbl")
        self._scratch = Page(BLOCK_SIZE)

    def cold(self) -> None:
        """Empty the cache."""
        self.bm.reset()

    def count(self, song: int, cfg: Config, rng) -> Observation:
        """SELECT COUNT(*) FROM plays WHERE song_id = song, under cfg."""
        if cfg.cache == "cold":
            self.bm.reset()
        reads0, misses0, evict0 = self.fm.reads, self.bm.misses, self.bm.evictions

        table = TableScan(self.bm, self.fm, TABLE, self.layout)
        if cfg.scan == "index":
            scan = IndexSelectScan(table, self.tree, song)
        elif cfg.scan == "full":
            scan = SelectScan(table, Predicate(("song_id", "=", song)))
        else:
            raise ValueError(f"unknown scan type {cfg.scan!r}")
        scan.before_first()
        n = 0
        while scan.next():
            n += 1
        scan.close()
        true_reads = self.bm.misses - misses0
        evictions = self.bm.evictions - evict0

        pad = dp.padding(cfg.k, cfg.eps_trace, cfg.delta_trace, rng) if cfg.pad else 0
        for _ in range(pad):
            # A dummy read goes straight to disk and bypasses the cache, so it
            # is visible to the observer but leaves the cache state unchanged.
            blk = BlockId(TABLE + ".tbl", rng.randrange(self.n_blocks))
            self.fm.read(blk, self._scratch)

        answer = dp.noisy_count(n, cfg.k, cfg.eps_answer, rng) if cfg.answer_noise else float(n)
        return Observation(n, answer, true_reads, pad, self.fm.reads - reads0, evictions)

    def close(self) -> None:
        self.fm.close()
