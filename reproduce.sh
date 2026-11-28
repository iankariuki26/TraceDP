#!/usr/bin/env bash
# Rerun every check and experiment from scratch (about 8 minutes).
# Usage, from the TraceDP folder:   bash reproduce.sh
set -euo pipefail

echo "== engine tests ==";            python3 test_btree.py | tail -1
                                      python3 test_btree.py --unit | tail -1
echo "== experiment-code checks ==";  python3 -m privacy.test_privacy | tail -1
echo "== padding guarantee ==";       python3 -m privacy.check_padding | grep "claim holds"
echo "== single-query probe ==";      python3 privacy/h1_probe.py . | tail -3

echo "== cross-query: ordinary targets (seed 1) =="
python3 -m privacy.run_cross_query --seed 1 --frames 16 32 64 128 | tail -7 | head -6

for seed in 1 2 3; do
  echo "== cross-query: worst-case target (seed $seed) =="
  python3 -m privacy.run_cross_query --seed "$seed" --canary --other-warmups 50 --frames 16 32 64 128 | tail -7 | head -6
  python3 -m privacy.run_audit --seed "$seed" --frames 32 --trials 100000 > /dev/null
done
python3 -m privacy.run_audit --seed 1 --frames 64 --trials 100000 > /dev/null

echo "== larger table: 200,000 rows (seed 1) =="
python3 -m privacy.run_cross_query --seed 1 --canary --other-warmups 50 --users 8000 --songs 1200 --frames 16 32 64 128 256 | tail -8 | head -7
python3 -m privacy.run_audit --seed 1 --frames 32 --users 8000 --songs 1200 --trials 100000 > /dev/null

echo "== cost per query against table size =="
python3 -m privacy.run_cost > /dev/null

echo
python3 -m privacy.summary
