"""Feasibility probe for H1 on microdb (does not modify microdb files).
Counts physical page reads (FileManager.read calls) for an index-backed COUNT,
on neighboring datasets D (with target user) and D' (without)."""
import sys, random, tempfile, shutil, math
sys.path.insert(0, sys.argv[1])
from file_manager import FileManager
from buffer_manager import BufferManager
from record_manager import Schema, Layout, TableScan
from btree import build_index, IndexSelectScan

class CountingFM(FileManager):
    def __init__(s, *a, **k):
        super().__init__(*a, **k); s.reads = 0; s.trace = []
    def read(s, block, page):
        s.reads += 1; s.trace.append(block.blknum); super().read(block, page)

def make_rows(seed, n_users=2000, n_songs=300, plays_per_user=25):
    rng = random.Random(seed)
    w = [1 / (i + 1) for i in range(n_songs)]          # Zipf popularity
    rows = []
    for u in range(n_users):
        for _ in range(plays_per_user):
            rows.append((u, rng.choices(range(n_songs), w)[0], rng.randrange(10)))
    rng.shuffle(rows)                                   # time order: interleaved
    return rows

def load(rows, d):
    fm = CountingFM(d, 4096); bm = BufferManager(fm, 64)
    lay = Layout(Schema().add_int_field("user_id").add_int_field("song_id").add_int_field("region"))
    ts = TableScan(bm, fm, "plays", lay)
    for u, s, r in rows:
        ts.insert(); ts.set_int("user_id", u); ts.set_int("song_id", s); ts.set_int("region", r)
    ts.close(); bm.flush_all()
    tree = build_index(bm, fm, "plays", lay, "song_id")
    return fm, lay, tree

def count_query(fm, lay, tree, song):
    bm = BufferManager(fm, 64)                          # cold pool per query
    fm.reads = 0
    idx = IndexSelectScan(TableScan(bm, fm, "plays", lay), tree, song)
    idx.before_first(); n = 0
    while idx.next(): n += 1
    idx.close()
    return n, fm.reads

def lap(rng, b):
    u = rng.random() - 0.5
    return -b * math.copysign(1, u) * math.log(1 - 2 * abs(u))

rows = make_rows(1)
# target: a user who played a rare song (tail of the Zipf)
song_users = {}
for u, s, r in rows: song_users.setdefault(s, set()).add(u)
rare = sorted(song_users, key=lambda s: len(song_users[s]))
results = []
for song in rare[:20]:
    target = sorted(song_users[song])[0]
    dA, dB = tempfile.mkdtemp(), tempfile.mkdtemp()
    try:
        fA, lA, tA = load(rows, dA)
        fB, lB, tB = load([r for r in rows if r[0] != target], dB)
        nA, rA = count_query(fA, lA, tA, song)
        nB, rB = count_query(fB, lB, tB, song)
        results.append((song, target, nA, nB, rA, rB))
        fA.close(); fB.close()
    finally:
        shutil.rmtree(dA); shutil.rmtree(dB)

print("song target | true count D, D' | physical reads D, D'")
for r in results: print(r)
diff = sum(1 for r in results if r[4] != r[5])
print(f"\nreads differ between D and D' in {diff}/{len(results)} targets")

# Attacker with DP-only output (eps=0.5, sensitivity = target's rows in that song, cap via max)
rng = random.Random(7); eps = 0.5; T = 2000
acc_out = acc_trace = 0; total = 0
for song, target, nA, nB, rA, rB in results:
    sens = max(1, nA - nB)
    for t in range(T):
        inD = rng.random() < 0.5
        n, rd = (nA, rA) if inD else (nB, rB)
        noisy = n + lap(rng, sens / eps)
        acc_out += ((noisy > (nA + nB) / 2) == inD)
        acc_trace += ((rd > (rA + rB) / 2) == inD) if rA != rB else (rng.random() < 0.5) == inD
        total += 1
print(f"membership accuracy from noisy answer only (eps={eps}): {acc_out/total:.3f}")
print(f"membership accuracy from page-read count:              {acc_trace/total:.3f}")

# keep the numbers for privacy/make_figures.py
import json, os
os.makedirs(os.path.join(sys.argv[1], "results"), exist_ok=True)
with open(os.path.join(sys.argv[1], "results", "h1_probe.json"), "w") as f:
    json.dump({"targets": len(results), "reads_differ": diff, "eps_answer": eps, "trials_per_target": T,
               "accuracy_noisy_answer": acc_out / total, "accuracy_read_count": acc_trace / total}, f, indent=2)
