"""
microdb - the buffer manager

A fixed pool of in-memory frames between the query layers and the disk. Every page 
a query touches goes through pin(). A page that is not in the pool is read from 
disk (a miss). The number of misses per query is the page-read count this project measures.
"""


from __future__ import annotations

from file_manager import BlockId, Page, FileManager

class BufferAbortError(Exception):
    """Raised by pin() when every frame in the pool is pinned."""


class Buffer:
    """One frame: room for one page, plus bookkeeping about it."""

    def __init__(self, fm: FileManager):
        self._fm = fm
        self.page = Page(fm.block_size)      # the bytes of the page
        self.block: BlockId | None = None    # which disk block is loaded; None = empty
        self.pins = 0                        # how many users hold this frame right now
        self.dirty = False                   # changed in memory, not yet written to disk
        self.last_used = 0                   # tick of the most recent pin (drives LRU)


    def contents(self) -> Page:
        return self.page


    def is_pinned(self) -> bool:
        return self.pins > 0


    def set_modified(self) -> None:
        self.dirty = True


    def flush(self) -> None:
        """Write the page back to disk, but only if it was changed."""
        if self.dirty and self.block is not None:
            self._fm.write(self.block, self.page)
            self.dirty = False


    def assign_to_block(self, block: BlockId) -> None:
        """Replace whatever this frame holds with `block`, read from disk."""
        self.flush()                         # save the old page first if it changed
        self._fm.read(block, self.page)      # THE physical read
        self.block = block
        self.dirty = False


    def clear(self) -> None:
        """Empty this frame (used by BufferManager.reset)."""
        self.flush()
        self.block = None
        self.last_used = 0   

class BufferManager:
    """A fixed pool of Buffers with LRU replacement, counters and a trace."""

    def __init__(self, fm: FileManager, num_buffers: int):
        self.fm = fm
        self.pool = [Buffer(fm) for _ in range(num_buffers)]
        self._tick = 0                       # logical clock: +1 on every pin
        self.hits = 0                        # pins served from the pool
        self.misses = 0                      # pins that needed a disk read
        self.evictions = 0                   # misses that pushed another page out
        self.trace: list | None = None       # None = tracing off


    def _find_existing(self, block: BlockId) -> Buffer | None:
        """checks to see if the page being looked for is already cached"""
        for b in self.pool:
            if b.block == block:
                return b
        return None
    

    def _choose_victim(self) -> Buffer | None:
        """The unpinned frame used longest ago (empty frames have last_used 0,
        so they are taken first). None if every frame is pinned."""
        candidates = [b for b in self.pool if not b.is_pinned()]
        if not candidates:
            return None
        return min(candidates, key=lambda b: b.last_used)
    

    def pin(self, block: BlockId) -> Buffer:
        self._tick += 1
        buf = self._find_existing(block)
        if buf is not None:
            self.hits += 1
            kind = "hit"
        else:
            buf = self._choose_victim()
            if buf is None:
                raise BufferAbortError(f"cannot pin {block}: every frame is pinned")
            self.misses += 1
            if buf.block is not None:
                self.evictions += 1
            buf.assign_to_block(block)
            kind = "miss"
        buf.pins += 1
        buf.last_used = self._tick
        if self.trace is not None:
            self.trace.append((kind, block.filename, block.blknum))
        return buf
    

    def unpin(self, buf: Buffer) -> None:
        if buf.pins <= 0:
            raise ValueError("unpin called on a frame with no pins (caller bug)")
        buf.pins -= 1


    def reset(self) -> None:
        """Cold cache: write back changed pages, then empty every frame."""
        if any(b.is_pinned() for b in self.pool):
            raise RuntimeError("reset() called while a frame is still pinned")
        for b in self.pool:
            b.clear()
        self._tick = 0


    def reset_counters(self) -> None:
        """Zero the counters (and the trace, if on) without touching the cache.
        ###-------This is the cold reset that I am implementing so that one query's page
        reads cannot depend on what ran before it"""
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        if self.trace is not None:
            self.trace = []


    def start_trace(self) -> None:
        self.trace = []


    def stop_trace(self) -> None:
        self.trace = None


    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def flush_all(self) -> None:
        for b in self.pool:
            b.flush()

