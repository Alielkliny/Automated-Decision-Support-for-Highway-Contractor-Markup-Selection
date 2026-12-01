#!/usr/bin/env bash
# Second held-out test (sealed reserve B): the frozen CBGM design, fitted on lettings to 2024-01-31,
# scored once on the lettings of 2024-02-01 to 2024-12-31. Uses a separate processed folder so the
# 2015-2023 results stay unchanged.
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
P=data/processed_2024
mkdir -p "$P" probes/test_b
date +%T
python -B scripts/10_parse_txdot.py --zips data/raw/txdot/sc --out-dir "$P" | tail -2
date +%T
python -B scripts/14_parse_items.py --zips data/raw/txdot/sc --processed "$P" | tail -2
date +%T
python -B scripts/11_features_fast.py --processed "$P" | tail -2
date +%T
python -B scripts/15_pricebook.py --processed "$P" | tail -2
date +%T
python -B scripts/13_framework_v2.py --processed "$P" --out-dir probes/test_b --train-end 2024-01-31 --eval-start 2024-02-01 \
  --eval-end 2024-12-31 --tag test2024 --bags 5 --no-extension | tail -5
date +%T
python -B scripts/17_pool_summary.py --pairs probes/test_b/i1b_test2024_pairs.csv --tag test2024_verdict --out-dir probes/test_b | tail -3
date +%T
